
"""
Generate publication-style comparison plots for:
Full Fine-Tuning, LoRA and QLoRA.

Input:
    results/analysis/run_level_metrics.csv

Output:
    results/analysis/plots/
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

RESULTS_FILE = Path("results/analysis/run_level_metrics.csv")
OUTPUT_DIR = Path("results/analysis/plots")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["full", "lora", "qlora"]

METHOD_LABELS = [
    "Full Fine-Tuning",
    "LoRA",
    "QLoRA"
]

# Read experiment results
if not RESULTS_FILE.exists():
    raise FileNotFoundError(
        f"Results file not found: {RESULTS_FILE}"
    )

df = pd.read_csv(RESULTS_FILE)

# Ensure all expected methods are present
if set(df["method"].unique()) != set(METHODS):
    raise ValueError(
        "Expected exactly three methods: full, lora and qlora."
    )

# Ensure three runs per method
counts = df.groupby("method").size()

if not all(counts.get(method, 0) == 3 for method in METHODS):
    raise ValueError(
        "Expected exactly three completed runs per method."
    )


# --------------------------------------------------
# 2. Prepare summary statistics
# --------------------------------------------------

summary = (
    df.groupby("method")
    .agg(
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),

        test_roc_auc_mean=("test_roc_auc", "mean"),
        test_roc_auc_std=("test_roc_auc", "std"),

        training_time_mean=("train_time_sec", "mean"),
        training_time_std=("train_time_sec", "std"),

        gpu_memory_mean=("peak_vram_mib", "mean"),
        gpu_memory_std=("peak_vram_mib", "std"),

        checkpoint_size_mean=("checkpoint_size_mib", "mean"),
        checkpoint_size_std=("checkpoint_size_mib", "std"),
    )
    .reindex(METHODS)
)


# Convert training time from seconds to hours
summary["training_time_mean"] /= 3600
summary["training_time_std"] /= 3600


# --------------------------------------------------
# 3. Plotting function
# --------------------------------------------------

def create_comparison_plot(
    mean_column,
    std_column,
    title,
    ylabel,
    filename,
    decimal_places=3,
    upper_limit=None,
):
    means = summary[mean_column]
    stds = summary[std_column]

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        METHOD_LABELS,
        means,
        yerr=stds,
        capsize=7,
        width=0.6,
        edgecolor="black",
        linewidth=0.7,
        error_kw={
            "elinewidth": 1.5,
            "capthick": 1.5
        },
    )

    # Numerical labels above bars
    for bar, mean, std in zip(bars, means, stds):
        label = f"{mean:.{decimal_places}f}"

        ax.annotate(
            label,
            xy=(
                bar.get_x() + bar.get_width() / 2,
                mean + std
            ),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title(title, fontsize=15, pad=15)
    ax.set_ylabel(ylabel, fontsize=12)

    ax.set_xlabel("Fine-Tuning Method", fontsize=12)

    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35
    )

    ax.set_axisbelow(True)

    # Start y-axis at zero
    ax.set_ylim(
        bottom=0,
        top=upper_limit if upper_limit else None
    )

    # Explain error bars
    ax.text(
        0.99,
        0.98,
        "Bars: mean | Error bars: ±1 SD (n=3)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# --------------------------------------------------
# 4. Generate five comparison plots
# --------------------------------------------------

# Plot 1: Test Macro-F1
create_comparison_plot(
    mean_column="test_macro_f1_mean",
    std_column="test_macro_f1_std",
    title="Test Macro-F1 Comparison",
    ylabel="Test Macro-F1",
    filename="macro_f1_comparison.png",
    decimal_places=4,
    upper_limit=1.05,
)


# Plot 2: Test ROC-AUC
create_comparison_plot(
    mean_column="test_roc_auc_mean",
    std_column="test_roc_auc_std",
    title="Test ROC-AUC Comparison",
    ylabel="Test ROC-AUC",
    filename="roc_auc_comparison.png",
    decimal_places=4,
    upper_limit=1.05,
)


# Plot 3: Training Time
create_comparison_plot(
    mean_column="training_time_mean",
    std_column="training_time_std",
    title="Training Time Comparison",
    ylabel="Training Time (hours)",
    filename="training_time_comparison.png",
    decimal_places=3,
)


# Plot 4: Peak GPU Memory
create_comparison_plot(
    mean_column="gpu_memory_mean",
    std_column="gpu_memory_std",
    title="Peak GPU Memory Comparison",
    ylabel="Peak GPU Memory (MiB)",
    filename="gpu_memory_comparison.png",
    decimal_places=2,
)


# Plot 5: Checkpoint Size
create_comparison_plot(
    mean_column="checkpoint_size_mean",
    std_column="checkpoint_size_std",
    title="Checkpoint Size Comparison",
    ylabel="Checkpoint Size (MiB)",
    filename="checkpoint_size_comparison.png",
    decimal_places=3,
)


# --------------------------------------------------
# 5. Print summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("EXPERIMENT SUMMARY")
print("=" * 55)

print(
    summary[
        [
            "test_macro_f1_mean",
            "test_roc_auc_mean",
            "training_time_mean",
            "gpu_memory_mean",
            "checkpoint_size_mean",
        ]
    ].round(4).to_string()
)

print("\n" + "=" * 55)
print("ALL FIVE PLOTS GENERATED SUCCESSFULLY")
print("=" * 55)

print(f"\nOutput directory: {OUTPUT_DIR.resolve()}")
