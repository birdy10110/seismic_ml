"""
check_cuda.py — Quick CUDA diagnostic for PyTorch
Run with: .venv311\Scripts\python check_cuda.py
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
    print(f"PyTorch version  : {torch.__version__}")
    print(f"CUDA available   : {torch.cuda.is_available()}")
    print(f"CUDA version     : {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"GPU              : {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM       : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        # Basic test
        x = torch.randn(100, 100).cuda()
        y = torch.randn(100, 100).cuda()
        z = x @ y
        print(f"GPU matrix multiply: OK — result shape {z.shape}")
    else:
        print("\nCUDA not available. Possible causes:")
        print("  1. NVIDIA driver outdated or corrupted")
        print("  2. PyTorch installed without proper CUDA support")
        print("  3. GPU not recognized by the system")
except ImportError as e:
    print(f"Error importing torch: {e}")
