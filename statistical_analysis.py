"""Aggregate independent run metrics and report mean/std by method."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd

METRICS = ["test_accuracy", "test_macro_f1", "test_balanced_accuracy", "test_roc_auc", "train_time_sec", "peak_vram_mib", "checkpoint_size_mib", "trainable_params"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--output_dir", default="results/analysis")
    args = p.parse_args()
    root = Path(args.results_dir)
    records = []
    for path in root.glob("*/metrics.json"):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    if not records:
        raise SystemExit(f"No metrics.json files found under {root.resolve()}. Run experiments first.")
    df = pd.DataFrame(records).sort_values(["method", "seed"])
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "run_level_metrics.csv", index=False)
    available = [m for m in METRICS if m in df.columns]
    summary = df.groupby("method")[available].agg(["mean", "std", "count"])
    summary.to_csv(out / "method_summary_mean_std.csv")
    print(df[["method", "seed"] + available].to_string(index=False))
    print("\nMean/std summary:\n", summary)
    print(f"\nSaved analysis files to {out.resolve()}")

if __name__ == "__main__": main()
