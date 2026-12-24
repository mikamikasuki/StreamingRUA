"""Offline reproduction entry point. No model credentials or requests."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_files():
    entries = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in entries:
        digest, filename = line.split("  ", 1)
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input {filename}")
    print(f"Verified {len(entries)} inputs", flush=True)


def run(*argv, directory="."):
    print(f"\n[{directory}] python {' '.join(argv)}", flush=True)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        MUJOCO_GL="disable",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    subprocess.run([sys.executable, *argv], cwd=ROOT / directory, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", action="store_true", help="Standard library only")
    parser.add_argument(
        "--sim", action="store_true", help="Also run one fixture from each Panda task"
    )
    args = parser.parse_args()
    check_files()
    run("-m", "unittest", "discover", "-s", "tests", "-q")
    run("-m", "unittest", "-q", directory="experiments/events")
    run("examples/reversal.py")
    run("examples/forecast.py")
    run("scripts/closure.py")
    if not args.core:
        run("scripts/paper_numbers.py")
        run("scripts/analyze.py")
        run("scripts/window_figure.py")
        run("scripts/overview.py")
    if args.sim:
        run("experiments/insertion/test_replay.py")
        run("experiments/interception/run.py", "--smoke")
        run("experiments/board/run.py", "--smoke")
    print("Offline checks complete.")


if __name__ == "__main__":
    main()
