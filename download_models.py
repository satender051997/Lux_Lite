"""
Download the MediaPipe model files and the Zero-DCE++ weights (enhancement baseline) into ./models  (works on Windows, Linux and macOS).

    python download_models.py
"""
import os
import urllib.request

MODELS = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    # Zero-DCE++ (Li, Guo & Loy, TPAMI 2021), official weights from the authors' repository
    "zerodce_pp_epoch99.pth":
        "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE_extension/main/Zero-DCE++/snapshots_Zero_DCE++/Epoch99.pth",
}

os.makedirs("models", exist_ok=True)
for name, url in MODELS.items():
    path = os.path.join("models", name)
    if os.path.exists(path) and os.path.getsize(path) > 10_000:
        print(f"[skip] {path} already exists")
        continue
    print(f"[download] {name} ...")
    try:
        urllib.request.urlretrieve(url, path)
        print(f"[ok] {path} ({os.path.getsize(path)/1e6:.1f} MB)")
    except Exception as e:
        print(f"[error] {e}\nDownload it manually in your browser from:\n  {url}\nand save it as {path}")
