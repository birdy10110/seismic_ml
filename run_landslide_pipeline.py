"""
run_landslide_pipeline.py
Orquestador del pipeline de detección de deslizamientos con Isolation Forest.

Pasos:
  1. Descarga Sentinel-2 L2A  (10_download_sentinel2.py)
  2. Extrae features           (11_extract_landslide_features.py)
  3. Isolation Forest          (12_train_isolation_forest.py)
  4. Visualización             (13_visualize_landslides.py)

Uso:
  python run_landslide_pipeline.py              # ejecuta los 4 pasos
  python run_landslide_pipeline.py --step 2     # reanuda desde el paso 2
  python run_landslide_pipeline.py --status     # muestra estado sin ejecutar
"""

import sys
import argparse
import subprocess
import time
from datetime import datetime
from pathlib import Path

PASOS = {
    1: ("Descarga Sentinel-2 L2A",           "10_download_sentinel2.py"),
    2: ("Extracción de features",             "11_extract_landslide_features.py"),
    3: ("Isolation Forest (entrenamiento)",   "12_train_isolation_forest.py"),
    4: ("Visualización",                      "13_visualize_landslides.py"),
}

# Archivos de control para detectar si cada paso ya completó
OUTPUTS = {
    1: Path("data/geodata/sentinel2"),
    2: Path("data/geodata/landslide_features.tif"),
    3: Path("data/risk/landslide_anomaly_score.tif"),
    4: Path("data/risk/landslide_map.png"),
}

LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def estado():
    print("\nEstado del pipeline de deslizamientos:")
    print("-" * 50)
    for step, (nombre, _) in PASOS.items():
        out  = OUTPUTS[step]
        done = out.exists()
        if step == 1:
            done = out.exists() and any(out.glob("*.SAFE"))
        tag  = "✓ COMPLETADO" if done else "  pendiente"
        print(f"  Paso {step}: [{tag}]  {nombre}")
    print()


def ejecutar_paso(step):
    nombre, script = PASOS[step]
    print(f"\n{'='*60}")
    print(f"Paso {step}: {nombre}")
    print(f"Script   : {script}")
    print(f"Inicio   : {datetime.now().strftime('%H:%M:%S')}")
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

    print(f"\n{'OK' if ok else 'ERROR'}  Paso {step} ({mins}m {secs}s)  →  log: {log}")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Pipeline de detección de deslizamientos")
    parser.add_argument("--step",   type=int, default=1,    help="Paso inicial (1-4)")
    parser.add_argument("--status", action="store_true",    help="Mostrar estado y salir")
    args = parser.parse_args()

    if args.status:
        estado()
        return

    estado()
    print(f"Iniciando desde paso {args.step}...\n")
    t_global = time.time()

    for step in range(args.step, len(PASOS) + 1):
        ok = ejecutar_paso(step)
        if not ok:
            print(f"\nPipeline detenido en paso {step}.")
            print(f"Para reanudar: python run_landslide_pipeline.py --step {step}")
            sys.exit(1)

    total = int(time.time() - t_global)
    print(f"\n{'='*60}")
    print(f"Pipeline completado en {total//60}m {total%60}s")
    print(f"Mapa de deslizamientos: data/risk/landslide_map.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
