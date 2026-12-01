"""
Extract hand + upper-body keypoints with MediaPipe Tasks under clean and degraded lighting.

Degradation is applied to each frame *in memory* before pose estimation, so no degraded
videos are written to disk. Output per (video, condition):
    <out>/<condition>/<vid_id>.npz  with
        hands      (T, 2, 21, 3)  x, y in pixels of the resized frame, z (MediaPipe relative depth * width)
        hand_score (T, 2)         handedness/detection score, 0 = hand not detected
        pose       (T, 7, 3)      nose, L/R shoulder, L/R elbow, L/R wrist (pixels, z*width)
        pose_vis   (T, 7)         MediaPipe visibility, 0 = pose not detected
        light      (T, 5)         lighting descriptor of the frame the estimator saw
        frame_idx  (T,)           original frame indices
        size       (2,)           (width, height) of processed frames
Slot 0 = signer's LEFT hand, slot 1 = signer's RIGHT hand.

Jobs: test videos -> all 10 conditions; train/val videos -> clean + one deterministic
random degraded condition (the paired copy used for distillation / reliability targets).

The script is resumable: finished files are skipped.

Example:
  python scripts/extract.py --index data/index.csv --out data/kp --workers 8 \
      --hand_model models/hand_landmarker.task --pose_model models/pose_landmarker_lite.task
"""
import argparse
import csv
import os
import sys
import time
import traceback
from multiprocessing import Pool
import multiprocessing as mp

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from luxhand.degrade import Degrader, lighting_descriptor, ALL_CONDITIONS, random_train_condition  # noqa
from luxhand.enhance import apply_operator, IAKEPolicy, OPERATORS  # noqa

POSE_IDS = [0, 11, 12, 13, 14, 15, 16]  # nose, Lsh, Rsh, Lel, Rel, Lwr, Rwr
L_WRIST_SLOT, R_WRIST_SLOT = 5, 6

_CFG = {}


def _init_worker(cfg):
    cv2.setNumThreads(1)
    _CFG.update(cfg)


def _make_landmarkers():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_CFG["hand_model"]),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=_CFG["min_conf"],
        min_hand_presence_confidence=_CFG["min_conf"],
        min_tracking_confidence=_CFG["min_conf"]))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_CFG["pose_model"]),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=_CFG["min_conf"],
        min_pose_presence_confidence=_CFG["min_conf"],
        min_tracking_confidence=_CFG["min_conf"]))
    image_hand = None
    if _CFG.get("enhance") in ("iake", "iake_safe"):
        image_hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_CFG["hand_model"]),
            running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=_CFG["min_conf"], min_hand_presence_confidence=_CFG["min_conf"]))
    return mp, hand, pose, image_hand


def _hands_from_result(hr, W, H):
    hl = []
    for k, lms in enumerate(hr.hand_landmarks):
        xyz = np.array([(lm.x * W, lm.y * H, lm.z * W) for lm in lms], np.float32)
        cat = hr.handedness[k][0] if hr.handedness and hr.handedness[k] else None
        hl.append((xyz, float(cat.score) if cat else 0.5, cat.category_name if cat else ""))
    return hl


def _assign_hands(hand_list, pose_xy, pose_ok, mirrored):
    """hand_list: list of (xyz (21,3), score, label). Returns slots [left, right]."""
    slots = [None, None]
    if not hand_list:
        return slots
    if pose_ok:
        lw, rw = pose_xy[L_WRIST_SLOT, :2], pose_xy[R_WRIST_SLOT, :2]
        if len(hand_list) == 1:
            d_l = np.linalg.norm(hand_list[0][0][0, :2] - lw)
            d_r = np.linalg.norm(hand_list[0][0][0, :2] - rw)
            slots[0 if d_l <= d_r else 1] = hand_list[0]
        else:
            a, b = hand_list[0], hand_list[1]
            c1 = np.linalg.norm(a[0][0, :2] - lw) + np.linalg.norm(b[0][0, :2] - rw)
            c2 = np.linalg.norm(a[0][0, :2] - rw) + np.linalg.norm(b[0][0, :2] - lw)
            slots = [a, b] if c1 <= c2 else [b, a]
        return slots
    # Fallback: MediaPipe handedness assumes a mirrored (selfie) image.
    for h in hand_list:
        is_left = (h[2] == "Left") if mirrored else (h[2] == "Right")
        s = 0 if is_left else 1
        if slots[s] is None or slots[s][1] < h[1]:
            slots[s] = h
    return slots


def process(job):
    vid_id, path, condition = job
    out_dir = os.path.join(_CFG["out"], condition)
    out_path = os.path.join(out_dir, f"{vid_id}.npz")
    if os.path.exists(out_path):
        return vid_id, condition, "skip", 0.0
    t0 = time.time()
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 1 or fps > 240:
            fps = 25.0
        # real recordings (condition "real_*") are used exactly as captured: no synthetic degradation
        degrader = (lambda im: im) if condition.startswith("real_") else Degrader(condition, vid_id)
        dry = _CFG["dry_run"]
        enhance = _CFG.get("enhance", "none")
        policy = None
        if enhance == "iake":
            policy = IAKEPolicy(max_tries=_CFG.get("iake_tries", 3))
        elif enhance == "iake_safe":
            policy = IAKEPolicy(max_tries=_CFG.get("iake_tries", 3), exclude_identity=True)
        if not dry:
            mp, hand_lm, pose_lm, img_hand_lm = _make_landmarkers()
        hands, hscore, pose, pvis, light, fidx, opidx = [], [], [], [], [], [], []
        size = None
        i = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % _CFG["stride"] != 0:
                continue
            h, w = frame.shape[:2]
            if w > _CFG["max_width"]:
                s = _CFG["max_width"] / w
                frame = cv2.resize(frame, (_CFG["max_width"], int(round(h * s))), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(degrader(rgb))
            H, W = rgb.shape[:2]
            size = (W, H)
            ld = lighting_descriptor(rgb)          # descriptor of the frame as captured
            light.append(ld)
            fidx.append(i)
            if enhance == "iake":
                cands = policy.candidates(ld)
                primary = cands[0]
            elif enhance == "iake_safe":
                cands = ["identity"] + policy.candidates(ld)   # original frame first, then enhancers
                primary = "identity"
            else:
                cands, primary = [enhance if enhance != "none" else "identity"], (enhance if enhance != "none" else "identity")
            img_rgb = np.ascontiguousarray(apply_operator(primary, rgb, ld))
            used = primary
            hp = np.zeros((2, 21, 3), np.float32)
            hs = np.zeros(2, np.float32)
            pp = np.zeros((7, 3), np.float32)
            pv = np.zeros(7, np.float32)
            if not dry:
                ts = int(round(i * 1000.0 / fps))
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
                pr = pose_lm.detect_for_video(img, ts)
                pose_ok = bool(pr.pose_landmarks)
                if pose_ok:
                    lms = pr.pose_landmarks[0]
                    for j, pid in enumerate(POSE_IDS):
                        lm = lms[pid]
                        pp[j] = (lm.x * W, lm.y * H, lm.z * W)
                        pv[j] = lm.visibility if lm.visibility is not None else 1.0
                hr = hand_lm.detect_for_video(img, ts)
                hl = _hands_from_result(hr, W, H)
                if policy is not None:
                    if hl:
                        if primary != "identity":
                            policy.success(primary)
                    else:  # IAKE fallback: try the next enhancement candidates (image mode)
                        for name in cands[1:]:
                            cand = np.ascontiguousarray(apply_operator(name, rgb, ld))
                            hl = _hands_from_result(img_hand_lm.detect(
                                mp.Image(image_format=mp.ImageFormat.SRGB, data=cand)), W, H)
                            if hl:
                                policy.success(name); used = name
                                break
                slots = _assign_hands(hl, pp, pose_ok and pv[L_WRIST_SLOT] > 0.1 and pv[R_WRIST_SLOT] > 0.1,
                                      _CFG["mirrored"])
                for s in range(2):
                    if slots[s] is not None:
                        hp[s], hs[s] = slots[s][0], max(slots[s][1], 1e-3)
            hands.append(hp); hscore.append(hs); pose.append(pp); pvis.append(pv)
            opidx.append(OPERATORS.index(used))
        cap.release()
        if not dry:
            hand_lm.close(); pose_lm.close()
            if img_hand_lm is not None:
                img_hand_lm.close()
        if not hands:
            raise RuntimeError("no frames decoded")
        os.makedirs(out_dir, exist_ok=True)
        tmp = out_path + ".tmp.npz"
        np.savez_compressed(tmp, hands=np.stack(hands), hand_score=np.stack(hscore), pose=np.stack(pose),
                            pose_vis=np.stack(pvis), light=np.stack(light), frame_idx=np.array(fidx),
                            size=np.array(size, np.float32), fps=np.float32(fps), op_idx=np.array(opidx, np.int8))
        os.replace(tmp, out_path)
        return vid_id, condition, "ok", time.time() - t0
    except Exception as e:  # keep going; failures are logged
        return vid_id, condition, f"FAIL: {e} | {traceback.format_exc(limit=1)}", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", default="data/kp")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--stride", type=int, default=2, help="process every Nth frame (2 = half frame rate)")
    ap.add_argument("--max_width", type=int, default=640)
    ap.add_argument("--min_conf", type=float, default=0.3,
                    help="low thresholds keep weak detections so the reliability gate can judge them")
    ap.add_argument("--hand_model", default="models/hand_landmarker.task")
    ap.add_argument("--pose_model", default="models/pose_landmarker_lite.task")
    ap.add_argument("--mirrored", action="store_true", help="set if the videos are selfie-mirrored")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--stall_min", type=float, default=10,
                    help="give up on remaining jobs if no video finishes for this many minutes")
    ap.add_argument("--all_cond_splits", default="test",
                    help="splits extracted under every lighting condition (others: clean + one random condition)")
    ap.add_argument("--test_conditions", default=",".join(ALL_CONDITIONS))
    ap.add_argument("--dry_run", action="store_true", help="skip MediaPipe (plumbing test only)")
    ap.add_argument("--enhance", default="none", choices=["none", "iake", "iake_safe"] + OPERATORS[1:],
                    help="pre-detector enhancement: none, iake (adaptive) or a fixed operator baseline")
    ap.add_argument("--iake_tries", type=int, default=3)
    args = ap.parse_args()

    if not args.dry_run:
        for m in (args.hand_model, args.pose_model):
            if not os.path.exists(m):
                raise SystemExit(f"Model file not found: {m}  (run download_models.sh)")

    splits = set(args.splits.split(","))
    test_conds = args.test_conditions.split(",")
    jobs = []
    with open(args.index) as f:
        for r in csv.DictReader(f):
            if r["split"] not in splits:
                continue
            if r.get("condition"):          # real-lighting index: one fixed, real condition per video
                conds = [r["condition"]]
            elif r["split"] in args.all_cond_splits.split(","):
                conds = test_conds
            else:
                conds = ["clean", random_train_condition(r["vid_id"])]
            jobs += [(r["vid_id"], r["path"], c) for c in conds]
    todo = [j for j in jobs if not os.path.exists(os.path.join(args.out, j[2], f"{j[0]}.npz"))]
    print(f"[extract] {len(jobs)} jobs, {len(todo)} remaining, {args.workers} workers")

    cfg = dict(out=args.out, stride=args.stride, max_width=args.max_width, min_conf=args.min_conf,
               hand_model=args.hand_model, pose_model=args.pose_model, mirrored=args.mirrored,
               dry_run=args.dry_run, enhance=args.enhance, iake_tries=args.iake_tries)
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "extract_log.txt"), "a")
    t0, done, fails = time.time(), 0, 0
    # A MediaPipe worker can die without raising (native crash); multiprocessing.Pool then waits forever for
    # its result. Guard: if no result arrives for --stall_min minutes, the jobs still pending are logged as
    # STALLED, the pool is killed and the script exits normally; a rerun retries them.
    pending = {(j[0], j[2]) for j in todo}
    pool = Pool(args.workers, initializer=_init_worker, initargs=(cfg,), maxtasksperchild=50)
    it = pool.imap_unordered(process, todo, chunksize=1)
    stalled = False
    try:
        while done < len(todo):
            try:
                vid, cond, status, dt = it.next(timeout=args.stall_min * 60)
            except mp.TimeoutError:
                stalled = True
                break
            done += 1
            pending.discard((vid, cond))
            if status.startswith("FAIL"):
                fails += 1
                log.write(f"{vid}\t{cond}\t{status}\n"); log.flush()
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                eta = el / done * (len(todo) - done)
                print(f"[extract] {done}/{len(todo)}  fails={fails}  elapsed={el/60:.1f}m  eta={eta/60:.1f}m",
                      flush=True)
    finally:
        if stalled:
            pool.terminate()
        else:
            pool.close()
        pool.join()
    if stalled:
        for vid, cond in sorted(pending):
            log.write(f"{vid}\t{cond}\tSTALLED: no result for {args.stall_min} min (worker crashed or hung)\n")
        fails += len(pending)
        print(f"[extract] no progress for {args.stall_min} min: {len(pending)} job(s) skipped as STALLED "
              f"(a rerun retries them)", flush=True)
    log.close()
    print(f"[extract] finished. failures: {fails} (see {args.out}/extract_log.txt)")


if __name__ == "__main__":
    main()
