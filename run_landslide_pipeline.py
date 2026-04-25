"""
run_landslide_pipeline.py
Orchestrator for the Isolation Forest landslide detection pipeline.

Steps:
  1. Download Sentinel-2 L2A  (10_download_sentinel2.py)
  2. Extract features          (11_extract_landslide_features.py)
  3. Isolation Forest          (12_train_isolation_forest.py)
  4. Visualization             (13_visualize_landslides.py)

Usage:
  python run_landslide_pipeline.py              # runs all 4 steps
  python run_landslide_pipeline.py --step 2     # resume from step 2
  python run_landslide_pipeline.py --status     # show status without running
"""

import sys
import argparse
import subprocess
import time
from datetime import datetime
from pathlib import Path

STEPS = {
    1: ("Download Sentinel-2 L2A",              "10_download_sentinel2.py"),
    2: ("Feature extraction",                    "11_extract_landslide_features.py"),
    3: ("Isolation Forest (training)",           "12_train_isolation_forest.py"),
    4: ("Visualization",                         "13_visualize_landslides.py"),
}

# Control files to detect whether each step has already completed
OUTPUTS = {
    1: Path("data/geodata/sentinel2"),
    2: Path("data/geodata/landslide_features.tif"),
    3: Path("data/risk/landslide_anomaly_score.tif"),
    4: Path("data/risk/landslide_map.png"),
}

LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def show_status():
    print("\nLandslide pipeline status:")
    print("-" * 50)
    for step, (name, _) in STEPS.items():
        out  = OUTPUTS[step]
        done = out.exists()
        if step == 1:
            done = out.exists() and any(out.glob("*.SAFE"))
        tag  = "✓ DONE" if done else "  pending"
        print(f"  Step {step}: [{tag}]  {name}")
    print()


def run_step(step):
    name, script = STEPS[step]
    print(f"\n{'='*60}")
    print(f"Step {step}: {name}")
    print(f"Script  : {script}")
    print(f"Start   : {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 60)

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    log  = LOG_DIR / f"landslide_step{step}_{ts}.log"

    cmd  = [sys.executable, "-u", script]
    env  = {"PYTHONUTF8": "1", **__import__("os").environ}

    t0   = time.time()
    with open(log, "w") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        for line in proc.stdout:
            print(line, end="")
            lf.write(line)
        proc.wait()

    elapsed = time.time() - t0
    mins    = int(elapsed // 60)
    secs    = int(elapsed % 60)
    ok      = proc.returncode == 0

    print(f"\n{'OK' if ok else 'ERROR'}  Step {step} ({mins}m {secs}s)  →  log: {log}")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Landslide detection pipeline")
    parser.add_argument("--step",   type=int, default=1,    help="Starting step (1-4)")
    parser.add_argument("--status", action="store_true",    help="Show status and exit")
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    show_status()
    print(f"Starting from step {args.step}...\n")
    t_global = time.time()

    for step in range(args.step, len(STEPS) + 1):
        ok = run_step(step)
        if not ok:
            print(f"\nPipeline stopped at step {step}.")
            print(f"To resume: python run_landslide_pipeline.py --step {step}")
            sys.exit(1)

    total = int(time.time() - t_global)
    print(f"\n{'='*60}")
    print(f"Pipeline completed in {total//60}m {total%60}s")
    print(f"Landslide map: data/risk/landslide_map.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
