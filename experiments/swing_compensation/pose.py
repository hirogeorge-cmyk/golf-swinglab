"""Keypoints for every frame of a video, using the same models as the app (via tools/split_swings.py).

The existing helpers are imported, not copied. The only addition: RTMPose's own confidence is kept
(split_swings.py stores 1.0 for points it took from RTMPose), so low-confidence frames can be flagged.
"""
import os, sys, json, hashlib
import numpy as np, cv2

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import split_swings as ss  # noqa: E402  (landmarker, detect, rtm_model, COCO2MP)


def _key(path, use_rtm):
    st = os.stat(path)
    return hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{use_rtm}".encode()).hexdigest()[:12]


def extract(path, cache_dir, use_rtm=True, log=print):
    """Returns dict(t[n], P[n,33,3] = x_px, y_px, confidence (NaN where nobody was found), fps, W, H, rtm)."""
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f"keypoints_{_key(path, use_rtm)}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        log("  骨格データは前回の結果を使います（作り直すときは --redo）")
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}

    rtm = None
    if use_rtm:
        try:
            from rtmlib import RTMPose
            m = ss.rtm_model()
            rtm = RTMPose(m, model_input_size=(192, 256), backend="onnxruntime", device="cpu") if m else None
        except Exception as e:
            log(f"  RTMPose を使えないので MediaPipe だけで続けます（{e}）")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けませんでした: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ts, Ps = [], []
    with ss.landmarker() as lm:
        k = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = k / fps
            p = ss.detect(lm, img, int(t * 1000))
            if p is None:
                p = np.full((33, 3), np.nan, np.float32)
            elif rtm is not None:
                x1, y1 = p[:, :2].min(0)
                x2, y2 = p[:, :2].max(0)
                h = y2 - y1
                try:
                    kp, sc = rtm(img, bboxes=[[x1 - 0.05 * h, y1 - 0.12 * h, x2 + 0.05 * h, y2 + 0.03 * h]])
                    for ci, mi in enumerate(ss.COCO2MP):
                        if sc[0][ci] > 0.3:  # same rule as the app
                            p[mi] = [kp[0][ci][0], kp[0][ci][1], min(1.0, float(sc[0][ci]))]
                except Exception as e:
                    log(f"  RTMPose: {e}")
            ts.append(t)
            Ps.append(p)
            k += 1
            if n and k % 60 == 0:
                log(f"  骨格を検出中… {round(k / n * 100)}%")
    cap.release()
    out = {"t": np.array(ts), "P": np.array(Ps, dtype=np.float32), "fps": float(fps), "W": W, "H": H, "rtm": rtm is not None}
    np.savez(cache, **out)
    return out
