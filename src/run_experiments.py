
# """
# Run the PEFT experiment grid across all configured seeds.

# Methods: full, lora, qlora
# Completed experiments are skipped using their metrics.json files.
# """

# from __future__ import annotations

# import argparse
# import json
# import subprocess
# import sys
# from pathlib import Path


# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment_grid.json"

# METHODS = ["full", "lora", "qlora"]


# def load_config(config_path: Path) -> dict:
#     if not config_path.exists():
#         raise FileNotFoundError(
#             f"Configuration file not found: {config_path}"
#         )

#     with config_path.open("r", encoding="utf-8") as file:
#         return json.load(file)


# def get_metrics_path(
#     config: dict,
#     method: str,
#     seed: int,
# ) -> Path:
#     learning_rate = config["methods"][method]["lr"]

#     output_dir = Path(config.get("output_dir", "results"))

#     if not output_dir.is_absolute():
#         output_dir = PROJECT_ROOT / output_dir

#     run_id = f"{method}_seed{seed}_lr{learning_rate:g}"

#     return output_dir / run_id / "metrics.json"


# def experiment_is_complete(
#     metrics_path: Path,
#     method: str,
#     seed: int,
#     learning_rate: float,
# ) -> bool:

#     if not metrics_path.is_file():
#         return False

#     try:
#         with metrics_path.open("r", encoding="utf-8") as file:
#             metrics = json.load(file)

#         if not isinstance(metrics, dict):
#             return False

#         # The current train_eval.py saves the learning rate
#         # under "learning_rate", not "lr".
#         saved_learning_rate = metrics.get(
#             "learning_rate",
#             metrics.get("lr"),
#         )

#         expected_run_id = (
#             f"{method}_seed{seed}_lr{learning_rate:g}"
#         )

#         required_keys = [
#             "run_id",
#             "method",
#             "seed",
#             "test_accuracy",
#             "test_macro_f1",
#             "test_roc_auc",
#         ]

#         if not all(key in metrics for key in required_keys):
#             return False

#         return (
#             metrics["run_id"] == expected_run_id
#             and metrics["method"] == method
#             and int(metrics["seed"]) == int(seed)
#             and saved_learning_rate is not None
#             and float(saved_learning_rate) == float(learning_rate)
#         )

#     except (
#         json.JSONDecodeError,
#         OSError,
#         TypeError,
#         ValueError,
#     ):
#         return False


# def parse_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser(
#         description="Run all configured PEFT experiments."
#     )

#     parser.add_argument(
#         "--config",
#         type=Path,
#         default=DEFAULT_CONFIG,
#         help="Path to experiment_grid.json",
#     )

#     parser.add_argument(
#         "--dry-run",
#         action="store_true",
#         help="Display the experiment plan without training.",
#     )

#     return parser.parse_args()


# def main() -> None:
#     args = parse_args()

#     config_path = args.config

#     if not config_path.is_absolute():
#         config_path = PROJECT_ROOT / config_path

#     config = load_config(config_path)

#     seeds = config.get("seeds", [])

#     if not seeds:
#         raise ValueError("No seeds found in the configuration.")

#     missing_methods = [
#         method
#         for method in METHODS
#         if method not in config.get("methods", {})
#     ]

#     if missing_methods:
#         raise ValueError(
#             f"Missing methods in configuration: {missing_methods}"
#         )

#     print("\n========== PEFT EXPERIMENT GRID ==========")
#     print(f"Configuration: {config_path}")
#     print(f"Methods: {METHODS}")
#     print(f"Seeds: {seeds}")
#     print("==========================================\n")

#     pending = []
#     completed_count = 0

#     for method in METHODS:
#         learning_rate = config["methods"][method]["lr"]

#         for seed in seeds:
#             metrics_path = get_metrics_path(
#                 config,
#                 method,
#                 seed,
#             )

#             if experiment_is_complete(
#                 metrics_path,
#                 method,
#                 seed,
#                 learning_rate,
#             ):
#                 completed_count += 1
#                 print(
#                     f"[SKIP] {method.upper()} | seed {seed} "
#                     "| valid metrics already exist"
#                 )
#             else:
#                 pending.append((method, seed, metrics_path))
#                 print(
#                     f"[PENDING] {method.upper()} | seed {seed}"
#                 )

#     total = len(METHODS) * len(seeds)

#     print("\n==========================================")
#     print(f"Total experiments: {total}")
#     print(f"Already completed: {completed_count}")
#     print(f"Remaining: {len(pending)}")
#     print("==========================================\n")

#     if args.dry_run:
#         print("DRY RUN: No training was started.")
#         return

#     if not pending:
#         print("All configured experiments are complete.")
#         return

#     for index, (method, seed, metrics_path) in enumerate(
#         pending,
#         start=1,
#     ):
#         print("\n" + "=" * 60)
#         print(f"EXPERIMENT {index}/{len(pending)}")
#         print(f"Method: {method.upper()}")
#         print(f"Seed: {seed}")
#         print("=" * 60 + "\n")

#         command = [
#             sys.executable,
#             "-m",
#             "src.train_eval",
#             "--method",
#             method,
#             "--config",
#             str(config_path),
#             "--seed",
#             str(seed),
#         ]

#         result = subprocess.run(
#             command,
#             cwd=PROJECT_ROOT,
#             check=False,
#         )

#         if result.returncode != 0:
#             print(
#                 f"\n[FAILED] {method.upper()} | seed {seed}"
#             )
#             print("Runner stopped because training failed.")
#             sys.exit(result.returncode)

#         learning_rate = config["methods"][method]["lr"]

#         if not experiment_is_complete(
#             metrics_path,
#             method,
#             seed,
#             learning_rate,
#         ):
#             print(
#                 "\n[ERROR] Training exited, but valid metrics "
#                 "were not found."
#             )
#             sys.exit(1)

#         print(
#             f"\n[COMPLETED] {method.upper()} | seed {seed}"
#         )

#     print("\n==========================================")
#     print("ALL REMAINING EXPERIMENTS COMPLETED")
#     print("==========================================")


# if __name__ == "__main__":
#     main()
