
"""Train and evaluate one full/LoRA/QLoRA IMDb experiment."""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import time

import numpy as np
import torch

from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

from src.data_utils import load_tokenizer, prepare_imdb_datasets
from src.metrics_utils import (
    compute_classification_metrics,
    get_directory_size_mb,
    get_peak_gpu_memory_mib,
    reset_gpu_memory_stats,
)
from src.model_factory import build_model, SUPPORTED_METHODS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train full fine-tuning, LoRA, or QLoRA on IMDb."
    )

    parser.add_argument(
        "--method",
        required=True,
        choices=SUPPORTED_METHODS,
    )

    parser.add_argument(
        "--config",
        default="configs/experiment_grid.json",
    )

    arguments = [
        ("seed", int),
        ("lr", float),
        ("epochs", int),
        ("batch_size", int),
        ("grad_accum", int),
        ("max_length", int),
        ("val_ratio", float),
        ("weight_decay", float),
        ("warmup_ratio", float),
        ("max_train_samples", int),
        ("max_val_samples", int),
        ("max_test_samples", int),
        ("lora_r", int),
        ("lora_alpha", int),
        ("lora_dropout", float),
    ]

    for name, arg_type in arguments:
        parser.add_argument(
            f"--{name}",
            type=arg_type,
            default=None,
        )

    parser.add_argument("--model_name", default=None)
    parser.add_argument("--dataset_name", default=None)
    parser.add_argument("--target_modules", nargs="+", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing completed run with the same method/seed/LR.",
    )

    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Run a small diagnostic run in a separate results/smoke_test directory.",
    )

    return parser.parse_args()


def resolve_config(args):
    config_path = pathlib.Path(args.config)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found: {config_path.resolve()}"
        )

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    cfg = dict(config)
    cfg.update(config["methods"][args.method])

    if args.smoke_test:
        cfg.update(config.get("smoke_test", {}))

    # Apply command-line overrides for keys already present in the config.
    for key, value in vars(args).items():
        if value is not None and key in cfg:
            cfg[key] = value

    # The experiment grid stores a list under "seeds", not a single
    # "seed" key. Therefore, resolve the requested CLI seed explicitly.
    # If no seed is supplied, retain the project's default seed of 42.
    cfg["seed"] = args.seed if args.seed is not None else config.get("seed", 42)

    # output_dir may not exist in the JSON config, so apply this CLI option
    # explicitly rather than relying on the generic key-overrides loop.
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir

    cfg.setdefault("output_dir", "results")

    return cfg


def best_validation_metrics(trainer):
    rows = [
        row
        for row in trainer.state.log_history
        if "eval_macro_f1" in row and "epoch" in row
    ]

    if not rows:
        return None, None

    best = max(
        rows,
        key=lambda row: row["eval_macro_f1"],
    )

    return (
        float(best["eval_macro_f1"]),
        float(best["epoch"]),
    )


def main():

    args = parse_args()
    cfg = resolve_config(args)

    method = args.method

    set_seed(cfg["seed"])

    run_id = (
        f"{method}_seed{cfg['seed']}_lr{cfg['lr']:g}"
    )

    results_root = pathlib.Path(cfg["output_dir"])

    # Keep smoke-test outputs completely separate from the nine full runs.
    # statistical_analysis.py scans results/<run_name>/metrics.json, so this
    # nested directory is also excluded from the full experiment summary.
    if args.smoke_test:
        results_root = results_root / "smoke_test"

    run_dir = results_root / run_id
    existing_metrics = run_dir / "metrics.json"

    # Never silently replace a completed experiment. Use --overwrite only
    # when an intentional rerun is required.
    if existing_metrics.exists() and not args.overwrite:
        raise FileExistsError(
            f"A completed run already exists at {run_dir.resolve()}. "
            "Choose a different seed/LR/output directory, or pass --overwrite "
            "to replace it intentionally."
        )

    run_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Tokenizer and dataset
    # --------------------------------------------------

    tokenizer = load_tokenizer(cfg["model_name"])

    datasets, collator = prepare_imdb_datasets(
        tokenizer=tokenizer,
        max_length=cfg["max_length"],
        val_ratio=cfg["val_ratio"],
        split_seed=42,
        max_train_samples=cfg.get("max_train_samples"),
        max_val_samples=cfg.get("max_val_samples"),
        max_test_samples=cfg.get("max_test_samples"),
        dataset_name=cfg["dataset_name"],
    )

    print(
        "Dataset sizes:",
        {name: len(dataset) for name, dataset in datasets.items()},
    )

    for split_name, dataset in datasets.items():
        labels = np.asarray(dataset["labels"])

        print(
            f"{split_name} label counts:",
            np.bincount(labels, minlength=2).tolist(),
        )

    # --------------------------------------------------
    # GPU precision
    # --------------------------------------------------

    use_bf16 = False
    use_fp16 = False

    if torch.cuda.is_available():

        capability_major, capability_minor = (
            torch.cuda.get_device_capability()
        )

        # Native BF16 is supported on Ampere and newer GPUs.
        # GTX 1650 is Turing (compute capability 7.5),
        # so it should use FP16 instead.
        use_bf16 = capability_major >= 8

        use_fp16 = not use_bf16

    precision = (
        "BF16" if use_bf16
        else "FP16" if use_fp16
        else "FP32"
    )

    print("Training precision:", precision)

    reset_gpu_memory_stats()

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model, param_stats = build_model(
        method=method,
        model_name=cfg["model_name"],
        pad_token_id=tokenizer.pad_token_id,
        lora_r=cfg.get("lora_r", 8),
        lora_alpha=cfg.get("lora_alpha", 16),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules=cfg.get(
            "target_modules",
            ["query_key_value"],
        ),
        use_bf16=use_bf16,
    )

    print("Parameter statistics:", param_stats)

    # --------------------------------------------------
    # Training arguments
    # --------------------------------------------------

    training_args = TrainingArguments(
        output_dir=str(run_dir / "trainer_checkpoints"),

        learning_rate=cfg["lr"],

        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],

        gradient_accumulation_steps=cfg["grad_accum"],

        num_train_epochs=cfg["epochs"],

        weight_decay=cfg["weight_decay"],
        warmup_ratio=cfg["warmup_ratio"],

        lr_scheduler_type="cosine",

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model="macro_f1",
        greater_is_better=True,

        save_total_limit=1,

        bf16=use_bf16,
        fp16=use_fp16,

        optim=(
            "paged_adamw_8bit"
            if method == "qlora"
            else "adamw_torch"
        ),

        seed=cfg["seed"],
        data_seed=cfg["seed"],

        logging_steps=50,

        report_to="none",
        remove_unused_columns=True,
    )

    # --------------------------------------------------
    # Trainer
    # --------------------------------------------------

    trainer = Trainer(
        model=model,
        args=training_args,

        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],

        processing_class=tokenizer,
        data_collator=collator,

        compute_metrics=compute_classification_metrics,

        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=2
            )
        ],
    )

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    print("\nStarting training...")

    start_time = time.perf_counter()

    train_output = trainer.train()

    train_seconds = time.perf_counter() - start_time

    best_f1, best_epoch = best_validation_metrics(trainer)

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------

    artifact_dir = run_dir / "best_artifact"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    trainer.model.save_pretrained(str(artifact_dir))
    tokenizer.save_pretrained(str(artifact_dir))

    checkpoint_mb = get_directory_size_mb(artifact_dir)

    # --------------------------------------------------
    # Test evaluation
    # --------------------------------------------------

    prediction = trainer.predict(datasets["test"])

    logits = (
        prediction.predictions[0]
        if isinstance(prediction.predictions, tuple)
        else prediction.predictions
    )

    preds = np.argmax(logits, axis=-1)
    labels = prediction.label_ids

    pred_counts = {
        str(int(key)): int(value)
        for key, value in zip(
            *np.unique(preds, return_counts=True)
        )
    }

    np.savez_compressed(
        run_dir / "test_predictions.npz",
        preds=preds,
        labels=labels,
        logits=logits,
    )

    test_metrics = prediction.metrics

    # --------------------------------------------------
    # Results summary
    # --------------------------------------------------

    summary = {
        "run_id": run_id,
        "method": method,
        "smoke_test": bool(args.smoke_test),

        "model_name": cfg["model_name"],
        "dataset_name": cfg["dataset_name"],

        "seed": cfg["seed"],

        "learning_rate": cfg["lr"],
        "epochs_configured": cfg["epochs"],

        "batch_size": cfg["batch_size"],
        "gradient_accumulation": cfg["grad_accum"],

        "effective_batch_size": (
            cfg["batch_size"] * cfg["grad_accum"]
        ),

        "max_length": cfg["max_length"],

        "total_params": param_stats["total_params"],
        "trainable_params": param_stats["trainable_params"],
        "trainable_pct": param_stats["trainable_pct"],

        "best_validation_macro_f1": best_f1,
        "best_validation_epoch": best_epoch,

        "train_loss": float(train_output.training_loss),
        "train_time_sec": round(train_seconds, 2),

        "peak_vram_mib": get_peak_gpu_memory_mib(),
        "checkpoint_size_mib": checkpoint_mb,

        "test_accuracy": float(test_metrics["test_accuracy"]),
        "test_precision": float(test_metrics["test_precision"]),
        "test_recall": float(test_metrics["test_recall"]),
        "test_positive_f1": float(test_metrics["test_f1"]),
        "test_macro_f1": float(test_metrics["test_macro_f1"]),
        "test_balanced_accuracy": float(
            test_metrics["test_balanced_accuracy"]
        ),
        "test_roc_auc": float(test_metrics["test_roc_auc"]),

        "test_prediction_counts": pred_counts,
    }

    metrics_path = run_dir / "metrics.json"

    metrics_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(
        "\nFINAL RESULTS\n"
        + json.dumps(summary, indent=2)
    )

    print(f"Saved: {metrics_path.resolve()}")


if __name__ == "__main__":
    main()
