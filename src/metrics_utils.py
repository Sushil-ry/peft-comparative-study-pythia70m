"""Classification metrics and resource instrumentation."""
from __future__ import annotations
import pathlib
from typing import Dict
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score


def compute_classification_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    logits = np.asarray(logits)
    labels = np.asarray(labels).astype(int).reshape(-1)
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(f"Expected logits of shape (N, 2), received {logits.shape}.")
    predictions = np.argmax(logits, axis=-1)
    precision, recall, positive_f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], average="binary", pos_label=1, zero_division=0
    )
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probabilities = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    auc = roc_auc_score(labels, probabilities[:, 1]) if np.unique(labels).size == 2 else float("nan")
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(positive_f1),
        "macro_f1": float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "roc_auc": float(auc),
    }


def reset_gpu_memory_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_peak_gpu_memory_mib() -> float:
    return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0


def get_directory_size_mb(path: pathlib.Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 ** 2), 4)
