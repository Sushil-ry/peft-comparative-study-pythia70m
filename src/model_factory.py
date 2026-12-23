"""Model and PEFT adapter factory for Pythia-70M IMDb classification."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

SUPPORTED_METHODS = ("full", "lora", "qlora")


def count_parameters(model: torch.nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": round(100.0 * trainable / total, 6) if total else 0.0,
    }


def build_model(
    method: str,
    model_name: str = "EleutherAI/pythia-70m",
    pad_token_id: int = 0,
    num_labels: int = 2,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: List[str] | None = None,
    use_bf16: bool = False,
) -> Tuple[torch.nn.Module, Dict[str, float]]:
    method = method.lower().strip()
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {method!r}; choose from {SUPPORTED_METHODS}.")

    if target_modules is None:
        target_modules = ["query_key_value"]  # GPT-NeoX fused QKV projection.

    if use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        compute_dtype = torch.bfloat16
    elif torch.cuda.is_available():
        compute_dtype = torch.float16
    else:
        compute_dtype = torch.float32

    if method == "qlora":
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA requires a CUDA-enabled GPU and a working bitsandbytes installation.")
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        base = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            quantization_config=quant_config,
            device_map="auto",
        )
        base.config.pad_token_id = pad_token_id
        base = prepare_model_for_kbit_training(base)
    else:
        # Full fine-tuning and LoRA use the same pretrained FP32 weights at load.
        # Trainer may use FP16/BF16 autocast during training to reduce VRAM.
        base = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            torch_dtype=torch.float32,
        )
        base.config.pad_token_id = pad_token_id

    if method == "full":
        model = base
    else:
        config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            modules_to_save=["score"],
            bias="none",
        )
        model = get_peft_model(base, config)

    return model, count_parameters(model)
