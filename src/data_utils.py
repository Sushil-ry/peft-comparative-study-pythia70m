
"""Deterministic, stratified IMDb data preparation."""

from __future__ import annotations

from typing import Tuple

from datasets import Dataset, DatasetDict, load_dataset

from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
)


def load_tokenizer(
    model_name: str = "EleutherAI/pythia-70m",
) -> PreTrainedTokenizerBase:

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    return tokenizer


def stratified_sample(
    dataset: Dataset,
    n_samples: int | None,
    seed: int,
    split_name: str,
) -> Dataset:

    if n_samples is None or n_samples >= len(dataset):
        return dataset

    if n_samples <= 0:
        raise ValueError(
            f"{split_name} sample count must be positive."
        )

    if len(dataset.unique("label")) < 2:
        raise ValueError(
            f"{split_name} dataset must contain both classes."
        )

    sampled = dataset.train_test_split(
        test_size=n_samples,
        stratify_by_column="label",
        seed=seed,
    )["test"]

    return sampled


def prepare_imdb_datasets(
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
    val_ratio: float = 0.1,
    split_seed: int = 42,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    dataset_name: str = "imdb",
) -> Tuple[DatasetDict, DataCollatorWithPadding]:

    if not 0.0 < val_ratio < 1.0:
        raise ValueError(
            "val_ratio must be between 0 and 1."
        )

    if max_length < 1:
        raise ValueError(
            "max_length must be positive."
        )

    # Load IMDb dataset
    raw = load_dataset(dataset_name)

    # Split the original training data into train and validation.
    split = raw["train"].train_test_split(
        test_size=val_ratio,
        stratify_by_column="label",
        seed=split_seed,
    )

    # Training subset
    train_ds = stratified_sample(
        dataset=split["train"],
        n_samples=max_train_samples,
        seed=split_seed + 1,
        split_name="Training",
    )

    # Validation subset
    val_ds = stratified_sample(
        dataset=split["test"],
        n_samples=max_val_samples,
        seed=split_seed + 2,
        split_name="Validation",
    )

    # Official IMDb test subset
    test_ds = stratified_sample(
        dataset=raw["test"],
        n_samples=max_test_samples,
        seed=split_seed + 3,
        split_name="Test",
    )

    ds = DatasetDict(
        {
            "train": train_ds,
            "validation": val_ds,
            "test": test_ds,
        }
    )

    # Tokenization
    def tokenize_batch(batch):

        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    tokenized = ds.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing IMDb",
    )

    tokenized = tokenized.rename_column(
        "label",
        "labels",
    )

    # Dynamic padding
    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
    )

    return tokenized, collator
