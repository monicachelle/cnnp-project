"""
Check that this machine can run the project (laptop, Colab or Kaggle).

Usage (from the pe_cssmnet folder):
    python scripts/check_env.py
"""
import importlib
import platform
import sys

ok = True


def show(name, value, good=True):
    global ok
    ok &= good
    print(f"  [{'OK' if good else '!!'}] {name:<22}: {value}")


print("Environment check")
show("Python", sys.version.split()[0], sys.version_info >= (3, 10))
show("OS", f"{platform.system()} {platform.release()}")
for mod in ["numpy", "scipy", "sklearn", "matplotlib", "pandas", "h5py", "yaml", "tqdm",
            "tensorboard", "thop", "onnx", "onnxruntime", "pytest"]:
    try:
        m = importlib.import_module(mod)
        show(mod, getattr(m, "__version__", "installed"))
    except ImportError:
        show(mod, "MISSING - pip install -r requirements.txt", False)

try:
    import torch
    show("PyTorch", torch.__version__)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    show("device", dev + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else
                          f" ({torch.get_num_threads()} threads)"))
    # complex tensors are needed by the new model (complex conv, state-space scan)
    z = torch.randn(4, 8, dtype=torch.cfloat, device=dev, requires_grad=True)
    w = torch.randn(8, 8, dtype=torch.cfloat, device=dev)
    loss = (z @ w).abs().sum()
    loss.backward()
    show("complex autograd", "works", z.grad is not None)
    phi = torch.tensor(0.7)
    rot = torch.polar(torch.ones(()), phi)
    show("complex rotation", "works", torch.allclose(((z * rot) @ w).abs(), (z @ w).abs(), atol=1e-5))
except ImportError:
    show("PyTorch", "MISSING - install it first (see requirements.txt)", False)

print("\nAll good." if ok else "\nFix the lines marked !! and run again.")
