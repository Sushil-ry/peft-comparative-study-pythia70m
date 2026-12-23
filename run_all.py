"""Run configured methods across seeds in isolated Python subprocesses."""
from __future__ import annotations
import argparse, json, pathlib, subprocess, sys


def main():
    p = argparse.ArgumentParser(description="Run full/LoRA/QLoRA benchmark grid.")
    p.add_argument("--config", default="configs/experiment_grid.json")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--methods", nargs="*", choices=["full", "lora", "qlora"])
    p.add_argument("--smoke_test", action="store_true")
    args = p.parse_args()
    cfg = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    methods = args.methods or list(cfg["methods"])
    for method in methods:
        for seed in cfg["seeds"]:
            cmd = [sys.executable, "-m", "src.train_eval", "--method", method,
                   "--config", args.config, "--seed", str(seed), "--output_dir", args.output_dir]
            if args.smoke_test: cmd.append("--smoke_test")
            print("\nLaunching:", method, "seed", seed, flush=True)
            subprocess.run(cmd, check=True)

if __name__ == "__main__": main()
