"""Clean-up and swing phases, rewritten in Python from the app's prepare() / analyze() (src/app.html).

Kept the same so the numbers can later move into the app unchanged:
  - gaps filled by linear interpolation
  - 5-frame median, then a centered moving average of about 0.15 s
  - impact  = peak of the (0.1 s smoothed) hand speed, then the lowest hands within +-0.1 s
  - top     = first frame where the hands reverse their sideways movement (fallback: last frame still at top height)
  - address = going back from the top, the end of the still period before the takeaway
Added here: points below the confidence limit are treated as missing (and flagged) before the clean-up.
"""
import numpy as np


def clean(t, P, vis_min=0.5, median_frames=5, average_seconds=0.15):
    """P[n,33,3] -> (smoothed xy[n,33,2], low[n,33] bool = point was missing / low confidence)."""
    n = len(t)
    xy = P[:, :, :2].astype(float).copy()
    conf = P[:, :, 2]
    low = ~(conf >= vis_min)  # NaN counts as low
    if (~low).any(axis=1).sum() < n * 0.4:
        raise RuntimeError("人物の骨格をほとんど検出できませんでした。全身が映る明るい動画で試してください。")
    xy[low] = np.nan
    idx = np.arange(n)
    for j in range(33):
        for c in range(2):
            v = xy[:, j, c]
            good = ~np.isnan(v)
            if good.sum() >= 2:
                xy[:, j, c] = np.interp(idx, idx[good], v[good])
            elif good.sum() == 1:
                xy[:, j, c] = v[good][0]
            else:
                xy[:, j, c] = 0.0
    # median over a few frames removes single-frame jumps
    h = median_frames // 2
    med = np.empty_like(xy)
    for i in range(n):
        med[i] = np.median(xy[max(0, i - h):min(n, i + h + 1)], axis=0)
    # centered moving average, about average_seconds wide (same as the app: half width = fps * 0.075, at least 2)
    fps = (n - 1) / (t[-1] - t[0]) if n > 1 and t[-1] > t[0] else 30
    hw = max(2, round(fps * average_seconds / 2))
    out = np.empty_like(med)
    for i in range(n):
        out[i] = med[max(0, i - hw):min(n, i + hw + 1)].mean(axis=0)
    return out, low, hw


def detect_view(xy):
    """'face' / 'dtl' / None, the app's rule: shoulder width over body length where the hands are lowest."""
    hy = (xy[:, 15, 1] + xy[:, 16, 1]) / 2
    k = max(5, round(len(xy) * 0.15))
    rs = []
    for i in np.argsort(-hy)[:k]:
        q = xy[i]
        sm, hm = (q[11] + q[12]) / 2, (q[23] + q[24]) / 2
        L = (np.linalg.norm(q[0] - sm) + np.linalg.norm(sm - hm) + (np.linalg.norm(q[23] - q[25]) + np.linalg.norm(q[24] - q[26])) / 2
             + (np.linalg.norm(q[25] - q[27]) + np.linalg.norm(q[26] - q[28])) / 2)
        rs.append(abs(q[11, 0] - q[12, 0]) / (L or 1))
    v = float(np.median(rs))
    return "face" if v > 0.18 else "dtl" if v < 0.13 else None


def phases(t, xy, slow=1.0):
    """Returns dict(adr, top, imp, fin, topHi, valid) as frame indices."""
    n = len(t)
    hands = (xy[:, 15] + xy[:, 16]) / 2
    tt = t / slow

    def idx_at(x):  # nearest frame to real time x
        return int(np.clip(np.searchsorted(tt, x), 0, n - 1))

    sp = np.zeros(n)
    for i in range(n):
        a, b = max(0, i - 1), min(n - 1, i + 1)
        sp[i] = 0 if a == b else np.linalg.norm(hands[b] - hands[a]) / ((t[b] - t[a]) / slow)
    sps = np.zeros(n)
    for i in range(n):  # +-0.05 s average
        m = (np.abs(t - t[i]) <= 0.05)
        sps[i] = sp[m].mean()
    pk = int(np.argmax(sps))
    imp = pk
    for i in range(idx_at(tt[pk] - 0.1), idx_at(tt[pk] + 0.1) + 1):
        if hands[i, 1] > hands[imp, 1]:
            imp = i
    lo0, hi0 = idx_at(tt[imp] - 2.5), idx_at(tt[imp] - 0.12)
    topHi, maxY = lo0, -1e9
    for i in range(lo0, hi0 + 1):
        if hands[i, 1] < hands[topHi, 1]:
            topHi = i
        maxY = max(maxY, hands[i, 1])
    tol = 0.03 * (maxY - hands[topHi, 1])
    for i in range(lo0, topHi + 1):  # first arrival at the top
        if hands[i, 1] <= hands[topHi, 1] + tol:
            topHi = i
            break
    vxs = np.zeros(n)
    for i in range(n):
        a, b = max(0, i - 2), min(n - 1, i + 2)
        vxs[i] = (hands[b, 0] - hands[a, 0]) / ((t[b] - t[a]) or 1)
    s0 = np.sign(vxs[idx_at(max(0, tt[topHi] - 0.3)):topHi + 1].sum()) or 1
    top = -1
    for i in range(topHi, imp - 2):
        if np.sign(vxs[i]) != s0 and np.sign(vxs[i + 1]) != s0 and np.sign(vxs[i + 2]) != s0:
            top = i
            break
    if top < 0 or tt[imp] - tt[top] < 0.12:
        minY, rng = hands[topHi, 1], maxY - hands[topHi, 1]
        top = topHi
        for i in range(topHi, imp):
            if hands[i, 1] <= minY + 0.04 * rng:
                top = i
    if tt[imp] - tt[top] < 0.12:
        top = topHi
    thr = sps[pk] * 0.08
    adr = topHi
    while adr > 0 and sps[adr] <= thr:
        adr -= 1
    while adr > 0 and sps[adr] > thr:
        adr -= 1
    if tt[topHi] - tt[adr] < 0.3:
        adr = idx_at(max(0, tt[topHi] - 1.0))
    fin = imp
    while fin < n - 1 and not (sps[fin] <= thr and tt[fin] - tt[imp] > 0.25):
        fin += 1
    d_down, d_back = tt[imp] - tt[top], tt[top] - tt[adr]
    valid = bool(topHi > adr and imp > top and sps[pk] > 0 and 0.1 <= d_down <= 1.0 and 0.3 <= d_back <= 3)
    return {"adr": int(adr), "top": int(top), "imp": int(imp), "fin": int(fin), "topHi": int(topHi), "valid": valid}
