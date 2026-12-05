import argparse
import os
import subprocess
import sys

import config


def run_step(cmd: list[str]) -> None:
    """Run a pipeline step and stop immediately if it fails."""
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full BloodMNIST pipeline.")
    parser.add_argument("--model_name", type=str, default=config.MODEL_NAME)
    parser.add_argument("--img_size", type=int, default=config.IMG_SIZE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LR)
    args = parser.parse_args()

    py = sys.executable

    if not os.path.exists(os.path.join(config.OUT_DIR, "folds.csv")):
        run_step([py, "make_folds.py"])

    run_step([
        py,
        "train.py",
        "--model_name", args.model_name,
        "--img_size", str(args.img_size),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
    ])

    run_step([py, "ensemble.py"])


if __name__ == "__main__":
    main()
