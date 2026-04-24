"""
check_cuda.py — Diagnóstico rápido de CUDA para PyTorch
Ejecutar con: .venv311\Scripts\python check_cuda.py
"""
import subprocess, sys

print(f"Python: {sys.version}")

# nvidia-smi
print("\n--- nvidia-smi ---")
result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(result.stdout if result.returncode == 0 else f"Error: {result.stderr.strip()}")

# PyTorch
print("--- PyTorch ---")
try:
    import torch
    print(f"Versión PyTorch : {torch.__version__}")
    print(f"CUDA disponible : {torch.cuda.is_available()}")
    print(f"CUDA versión    : {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"GPU             : {torch.cuda.get_device_name(0)}")
        print(f"VRAM total      : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        # Test básico
        x = torch.randn(100, 100).cuda()
        y = torch.randn(100, 100).cuda()
        z = x @ y
        print(f"Multiplicación en GPU: OK — resultado shape {z.shape}")
    else:
        print("\nCUDA no disponible. Posibles causas:")
        print("  1. Driver NVIDIA desactualizado o corrupto")
        print("  2. PyTorch instalado sin soporte CUDA correcto")
        print("  3. GPU no reconocida por el sistema")
except ImportError as e:
    print(f"Error al importar torch: {e}")
