"""
STEP 0 — Check that everything is installed correctly and that your GPU works.

Run in the VS Code terminal:
    python setup_check.py

It checks: Python version, every library, the GPU (with a real mini training step on it),
the MediaPipe model files, and recommends a batch size for your GPU memory.
Every line ends in [OK], [WARN] or [FAIL]. Fix every [FAIL] before continuing.
"""
import importlib
import os
import sys

OK, WARN, FAIL = "[OK]", "[WARN]", "[FAIL]"
problems = 0


def report(status, msg):
    global problems
    if status == FAIL:
        problems += 1
    print(f"{status:7s} {msg}")


print("=" * 70)
print("LUX-Hand Lite environment check")
print("=" * 70)

# 1. Python version --------------------------------------------------------------
v = sys.version_info
if (3, 9) <= (v.major, v.minor) <= (3, 12):
    report(OK, f"Python {v.major}.{v.minor}.{v.micro}")
else:
    report(FAIL, f"Python {v.major}.{v.minor} — MediaPipe needs Python 3.9–3.12 (3.11 recommended)")

# 2. Libraries -------------------------------------------------------------------
for name, pip_name in [("numpy", "numpy"), ("scipy", "scipy"), ("pandas", "pandas"),
                       ("matplotlib", "matplotlib"), ("cv2", "opencv-python"), ("mediapipe", "mediapipe"),
                       ("torch", "torch (see GUIDE step 5)")]:
    try:
        m = importlib.import_module(name)
        report(OK, f"{name} {getattr(m, '__version__', '')}")
    except Exception as e:
        report(FAIL, f"{name} not importable ({e}). Install: pip install {pip_name}")

# 3. MediaPipe Tasks API -----------------------------------------------------------
try:
    from mediapipe.tasks.python import vision  # noqa
    assert hasattr(vision, "HandLandmarker") and hasattr(vision, "PoseLandmarker")
    report(OK, "MediaPipe Tasks API (HandLandmarker, PoseLandmarker) available")
except Exception as e:
    report(FAIL, f"MediaPipe Tasks API missing ({e}). Try: pip install --upgrade mediapipe")

for f in ["models/hand_landmarker.task", "models/pose_landmarker_lite.task"]:
    if os.path.exists(f) and os.path.getsize(f) > 100_000:
        report(OK, f"model file {f} ({os.path.getsize(f)/1e6:.1f} MB)")
    else:
        report(WARN, f"model file {f} missing — run: python download_models.py")

# 4. GPU -------------------------------------------------------------------------
recommended_bs = None
try:
    import torch
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        report(OK, f"CUDA GPU: {name} ({mem:.1f} GB), PyTorch CUDA {torch.version.cuda}")
        recommended_bs = 64 if mem >= 7 else (32 if mem >= 4 else 16)
        # a real mini training step of the full model on the GPU with mixed precision
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from luxhand.models import build_model
        from luxhand.data import J
        dev = torch.device("cuda")
        model = build_model("luxhand", 50, gate=True, complete=True, film=True).to(dev)
        opt = torch.optim.AdamW(model.parameters(), 1e-3)
        scaler = torch.amp.GradScaler("cuda")
        B, T = recommended_bs, 64
        x = torch.randn(B, T, J, 3, device=dev); c = torch.rand(B, T, J, device=dev)
        l = torch.rand(B, T, 5, device=dev); y = torch.randint(0, 50, (B,), device=dev)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(model(x, c, l)["logits"].float(), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        report(OK, f"GPU training step works (batch {B}, peak memory {peak:.2f} GB)")
    else:
        report(FAIL, "PyTorch cannot see a CUDA GPU. Most common cause: the CPU-only PyTorch was "
                     "installed. Reinstall PyTorch with the CUDA command from pytorch.org (GUIDE step 5). "
                     "Also check `nvidia-smi` works in the terminal.")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            report(WARN, "Apple GPU (MPS) found: training works but mixed precision is disabled.")
except Exception as e:
    report(FAIL, f"GPU test failed: {e}")

# 5. CPU cores (for keypoint extraction) --------------------------------------------
n = os.cpu_count() or 1
report(OK if n >= 4 else WARN, f"{n} CPU cores -> use --workers {max(1, n - 1)} for extraction")

print("=" * 70)
if recommended_bs:
    print(f"Recommended training batch size for your GPU: --bs {recommended_bs}")
print("ALL GOOD — continue with run_day1.py" if problems == 0 else
      f"{problems} problem(s) found — fix the [FAIL] lines above, then run this check again.")
