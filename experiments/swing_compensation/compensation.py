#!/usr/bin/env python3
"""Swing compensation test (prototype, not part of the app).

usage:
  python3 compensation.py VIDEO --view face|dtl [--hand R|L] [--slow 1]
                          [--adr N] [--top N] [--imp N] [--out DIR] [--config config.json] [--no-rtm] [--redo]

  --view face : 正面（腰の横ずれ・頭の上下動）
  --view dtl  : 後方（伸び上がり・前傾角の変化・頭の上下動）
  --adr/--top/--imp : 自動検出がずれたとき、コマ番号で上書き（コマ番号はグラフと frames.csv に出ます）

Outputs (default: <video name>_代償動作/ next to the video):
  annotated.mp4  骨格と基準線を重ねた動画（局面で一時停止して数値を表示）
  graphs.png     各指標の時系列（局面に縦線）
  summary.csv / summary.json  アドレス・トップ・インパクトの値と変化量、仮の判定
  frames.csv     コマごとの値（低信頼のコマに印）
"""
import argparse, csv, json, os, shutil, subprocess, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pose  # noqa: E402
import phases as ph  # noqa: E402

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]
PH_NAMES = {"adr": "アドレス", "top": "トップ", "imp": "インパクト"}
JUDGE = {0: "問題なし", 1: "ボーダー", 2: "大きい", None: "判定なし"}


def mid(a, b):
    return (a + b) / 2


# ---------------------------------------------------------------- metrics
def compute(xy, low, P, view, hand, idx):
    """Per-frame series + reference info. idx = dict(adr, top, imp)."""
    a = idx["adr"]
    lead_hip, trail_hip = (23, 24) if hand == "R" else (24, 23)
    pel = mid(xy[:, 23], xy[:, 24])
    sh = mid(xy[:, 11], xy[:, 12])
    hands = mid(xy[:, 15], xy[:, 16])
    S, info, used = {}, {}, {}

    # head: middle of the ears when they are reliable, otherwise the nose (one choice per video, so no jumps)
    ears_ok = (~low[:, 7] & ~low[:, 8]).mean()
    if ears_ok >= 0.8:
        head, info["head_point"], used["head"] = mid(xy[:, 7], xy[:, 8]), "両耳の中点", [7, 8]
    else:
        head, info["head_point"], used["head"] = xy[:, 0].copy(), "鼻", [0]
    ank0 = mid(xy[a, 27], xy[a, 28])
    body0 = float(ank0[1] - head[a, 1])
    S["head_up_px"] = -(head[:, 1] - head[a, 1])
    S["head_up_pct"] = S["head_up_px"] / body0 * 100
    info["head_to_ankle_px"] = body0

    if view == "face":
        hipw0 = float(abs(xy[a, 23, 0] - xy[a, 24, 0]))
        tdir = np.sign(xy[a, lead_hip, 0] - xy[a, trail_hip, 0]) or 1.0
        S["sway_px"] = (pel[:, 0] - pel[a, 0]) * tdir
        S["sway_pct"] = S["sway_px"] / hipw0 * 100
        info.update(hip_width_px=hipw0, target_direction="画面の右" if tdir > 0 else "画面の左", pelvis_x_address=float(pel[a, 0]))
        used["sway"] = [23, 24]
    else:
        ball = np.sign(hands[a, 0] - pel[a, 0]) or 1.0
        thigh0 = float((np.linalg.norm(xy[a, 23] - xy[a, 25]) + np.linalg.norm(xy[a, 24] - xy[a, 26])) / 2)
        S["ee_px"] = (pel[:, 0] - pel[a, 0]) * ball
        S["ee_pct"] = S["ee_px"] / thigh0 * 100
        v = sh - pel
        S["spine_deg"] = np.degrees(np.arctan2(v[:, 0] * ball, -v[:, 1]))
        info.update(thigh_px=thigh0, ball_direction="画面の右" if ball > 0 else "画面の左", pelvis_x_address=float(pel[a, 0]))
        used["ee"] = [23, 24]
        used["spine"] = [11, 12, 23, 24]
    return S, info, used, pel, sh, head


def judge(v, th):
    if v is None or th is None:
        return None
    return 0 if v <= th["ok"] else 1 if v <= th["border"] else 2


def low_near(low, joints, i, r=2):
    return bool(low[max(0, i - r):i + r + 1][:, joints].any())


def summarize(S, info, used, low, view, idx, cfg):
    T = cfg["thresholds"]
    rows = []

    def row(key, name, unit, series, jtop, jimp, note, joints):
        """jtop / jimp = (threshold key, value function) used to judge the top / impact, or None."""
        vals = {p: float(series[idx[p]]) for p in ("adr", "top", "imp")}
        flags = [PH_NAMES[p] for p in ("adr", "top", "imp") if low_near(low, joints, idx[p])]

        def jd(spec):
            if not spec:
                return None, None
            v = spec[1](vals)
            return judge(v, T.get(spec[0])), round(v, 1)
        jt, vt = jd(jtop)
        ji, vi = jd(jimp)
        both = [x for x in (jt, ji) if x is not None]
        rows.append({"指標": name, "単位": unit, "アドレス": round(vals["adr"], 1), "トップ": round(vals["top"], 1),
                     "インパクト": round(vals["imp"], 1), "変化（トップ）": round(vals["top"] - vals["adr"], 1),
                     "変化（インパクト）": round(vals["imp"] - vals["adr"], 1),
                     "判定（トップ）": JUDGE[jt], "判定（インパクト）": JUDGE[ji], "判定（仮・総合）": JUDGE[max(both) if both else None],
                     "判定に使った値（トップ／インパクト）": f"{'' if vt is None else vt} / {'' if vi is None else vi}",
                     "説明": note, "低信頼の局面": "・".join(flags), "key": key})

    if view == "face":
        row("sway_pct", "腰の横ずれ（股関節の幅に対する％）", "%", S["sway_pct"],
            ("sway_top_trail_pct", lambda v: max(0.0, v["adr"] - v["top"])), ("sway_impact_target_pct", lambda v: max(0.0, v["imp"] - v["adr"])),
            "＋＝目標側、−＝目標と反対側。トップは目標と反対側へのずれ、インパクトは目標側へのずれで判定", used["sway"])
        row("sway_px", "腰の横ずれ（ピクセル）", "px", S["sway_px"], None, None, "参考：画面上の移動量", used["sway"])
    else:
        row("ee_pct", "伸び上がり（太ももの長さに対する％）", "%", S["ee_pct"],
            None, ("early_extension_impact_pct", lambda v: max(0.0, v["imp"] - v["adr"])), "＋＝ボール側へ出た。インパクトで判定", used["ee"])
        row("ee_px", "伸び上がり（ピクセル）", "px", S["ee_px"], None, None, "参考：画面上の移動量", used["ee"])
        row("spine_deg", "前傾角（垂直からの角度）", "°", S["spine_deg"],
            None, ("spine_change_impact_deg", lambda v: max(0.0, v["adr"] - v["imp"])),
            "大きいほど前に傾いている。インパクトで起き上がった量で判定。トップは肩の回転で見かけが変わるため参考値", used["spine"])
    row("head_up_pct", "頭の上下動（頭〜足首の長さに対する％）", "%", S["head_up_pct"],
        ("head_vertical_pct", lambda v: abs(v["top"] - v["adr"])), ("head_vertical_pct", lambda v: abs(v["imp"] - v["adr"])),
        f"＋＝上がった。頭の位置＝{info['head_point']}", used["head"])
    row("head_up_px", "頭の上下動（ピクセル）", "px", S["head_up_px"], None, None, "参考：画面上の移動量", used["head"])
    return rows


# ---------------------------------------------------------------- drawing helpers
def find_font():
    for p in ["/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
              "/System/Library/Fonts/Hiragino Sans GB.ttc", "/Library/Fonts/Arial Unicode.ttf",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:
        if os.path.exists(p):
            return p
    return None


class Text:
    """Japanese text on OpenCV images through Pillow; falls back to plain OpenCV (ASCII only)."""

    def __init__(self):
        self.path = find_font()
        self.cache = {}
        try:
            from PIL import Image, ImageDraw, ImageFont  # comes with matplotlib
            self.PIL = (Image, ImageDraw, ImageFont)
        except Exception:
            self.PIL = None

    def put(self, img, lines, xy, size, color=(255, 255, 255), bg=(0, 0, 0, 170)):
        if not self.PIL or not self.path:
            y = xy[1]
            for s in lines:
                cv2.putText(img, s.encode("ascii", "ignore").decode(), (xy[0], y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 30, color, 2, cv2.LINE_AA)
                y += int(size * 1.4)
            return img
        Image, ImageDraw, ImageFont = self.PIL
        if size not in self.cache:
            self.cache[size] = ImageFont.truetype(self.path, size)
        f = self.cache[size]
        im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        lh = int(size * 1.45)
        w = max(d.textlength(s, font=f) for s in lines) if lines else 0
        d.rectangle([xy[0] - 12, xy[1] - 10, xy[0] + w + 12, xy[1] + lh * len(lines) + 6], fill=bg)
        for k, s in enumerate(lines):
            d.text((xy[0], xy[1] + k * lh), s, font=f, fill=color[::-1] + (255,))
        im = Image.alpha_composite(im, ov)
        return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def annotate_video(path, out_mp4, xy, low, idx, view, S, rows, pel, sh, head, fps, W, H):
    k = min(1.0, 1280 / max(W, H))
    size = (int(round(W * k / 2) * 2), int(round(H * k / 2) * 2))
    tmp = out_mp4 + ".tmp.mp4"
    wr = None
    for cc in ("avc1", "mp4v"):
        wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*cc), fps, size)
        if wr.isOpened():
            break
    tx = Text()
    a = idx["adr"]
    s = max(2, round(max(size) / 360))
    by_phase = {idx[p]: p for p in ("adr", "top", "imp")}
    vals = {r["key"]: r for r in rows}
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        ok, img = cap.read()
        if not ok or i >= len(xy):
            break
        img = cv2.resize(img, size) if k != 1 else img
        q = xy[i] * k
        # reference lines from the address
        px0 = int(pel[a, 0] * k)
        cv2.line(img, (px0, 0), (px0, size[1]), (255, 190, 80), s, cv2.LINE_AA)  # pelvis at address (vertical)
        hy0 = int(head[a, 1] * k)
        cv2.line(img, (0, hy0), (size[0], hy0), (120, 230, 140), s, cv2.LINE_AA)  # head height at address
        if view == "dtl":  # posture line: address (thin, grey) and now (white), pelvis -> shoulders, extended
            for P0, P1, col, w in ((pel[a], sh[a], (170, 170, 170), s), (pel[i], sh[i], (255, 255, 255), s + 1)):
                p0, p1 = P0 * k, P1 * k
                d = p1 - p0
                cv2.line(img, tuple(int(v) for v in p0 - d * 0.3), tuple(int(v) for v in p1 + d * 0.5), col, w, cv2.LINE_AA)
        for u, v in BONES:
            cv2.line(img, (int(q[u, 0]), int(q[u, 1])), (int(q[v, 0]), int(q[v, 1])), (106, 168, 201), s, cv2.LINE_AA)
        for j in (0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            col = (60, 60, 255) if low[i, j] else (255, 255, 255)  # red = low confidence (interpolated)
            cv2.circle(img, (int(q[j, 0]), int(q[j, 1])), s + 2, col, -1, cv2.LINE_AA)
        pc = (int(pel[i, 0] * k), int(pel[i, 1] * k))
        cv2.circle(img, pc, s + 4, (255, 190, 80), -1, cv2.LINE_AA)
        hc = (int(head[i, 0] * k), int(head[i, 1] * k))
        cv2.circle(img, hc, s + 4, (120, 230, 140), -1, cv2.LINE_AA)
        fs = max(16, size[0] // 32)
        img = tx.put(img, [f"コマ {i}  {i / fps:.2f}秒"], (16, 16), fs)
        wr.write(img)
        if i in by_phase:  # pause on each phase with the numbers
            p = by_phase[i]
            col = {"adr": "アドレス", "top": "トップ", "imp": "インパクト"}[p]
            key = {"adr": "アドレス", "top": "トップ", "imp": "インパクト"}[p]
            lines = [f"【{col}】"]
            for r in rows:
                if r["単位"] == "px":
                    continue
                jj = r.get(f"判定（{key}）") if p != "adr" else None
                lines.append(f"{r['指標'].split('（')[0]}: {r[key]:+.1f}{r['単位']}" + (f"（{jj}）" if jj and jj != "判定なし" else ""))
            frame = tx.put(img, lines, (16, 16 + int(fs * 1.8)), fs)
            for _ in range(int(fps * 0.9)):
                wr.write(frame)
        i += 1
    cap.release()
    wr.release()
    if shutil.which("ffmpeg"):  # H.264 so it plays everywhere (QuickTime, iPhone)
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", out_mp4])
        if r.returncode == 0:
            os.remove(tmp)
            return
    os.replace(tmp, out_mp4)


def graphs(out_png, t, S, low, used, idx, view, info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    jp = None
    for name in ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans CJK JP", "WenQuanYi Zen Hei"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            jp = name
            break
    if jp:
        plt.rcParams["font.family"] = jp
    plt.rcParams["axes.unicode_minus"] = False
    L = (lambda ja, en: ja) if jp else (lambda ja, en: en)
    items = ([("sway_pct", L("腰の横ずれ（％・＋＝目標側）", "Hip sway (% hip width, + = target)"), used["sway"])] if view == "face" else
             [("ee_pct", L("伸び上がり（％・＋＝ボール側）", "Early extension (% thigh, + = ball)"), used["ee"]),
              ("spine_deg", L("前傾角（°）", "Spine tilt (deg)"), used["spine"])])
    items.append(("head_up_pct", L("頭の上下動（％・＋＝上）", "Head up/down (% head-ankle, + = up)"), used["head"]))
    fig, axs = plt.subplots(len(items), 1, figsize=(10, 2.8 * len(items)), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, (key, title, joints) in zip(axs, items):
        ax.plot(t, S[key], color="#B08636", lw=2)
        lowf = low[:, joints].any(axis=1)
        if lowf.any():
            ax.fill_between(t, 0, 1, where=lowf, transform=ax.get_xaxis_transform(), color="#E0605A", alpha=0.15, lw=0,
                            label=L("低信頼（補間）", "low confidence"))
            ax.legend(loc="upper left", fontsize=8)
        for p, c in (("adr", "#3F95C2"), ("top", "#7A7A7A"), ("imp", "#C0392B")):
            ax.axvline(t[idx[p]], color=c, ls="--", lw=1)
            ax.text(t[idx[p]], 1.0, " " + L(PH_NAMES[p], p) + f" #{idx[p]}", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=c)
        ax.axhline(S[key][idx["adr"]], color="#999", lw=0.8)
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(alpha=0.25)
    axs[-1].set_xlabel(L("時間（秒）", "time (s)"))
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--view", required=True, choices=["face", "dtl"], help="face=正面, dtl=後方")
    ap.add_argument("--hand", default="R", choices=["R", "L"], help="R=右打ち, L=左打ち")
    ap.add_argument("--slow", type=float, default=1, help="スローで書き出した動画の倍率（通常は 1）")
    ap.add_argument("--adr", type=int)
    ap.add_argument("--top", type=int)
    ap.add_argument("--imp", type=int)
    ap.add_argument("--out")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--no-rtm", action="store_true", help="高精度モデル（RTMPose）を使わない")
    ap.add_argument("--redo", action="store_true", help="骨格の検出をやり直す（前回の結果を使わない）")
    a = ap.parse_args()

    cfg = json.load(open(a.config, encoding="utf-8"))
    stem = os.path.splitext(os.path.basename(a.video))[0]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.video)), f"{stem}_代償動作_{a.view}")
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(HERE, ".cache")
    if a.redo:
        for f in os.listdir(cache) if os.path.isdir(cache) else []:
            os.remove(os.path.join(cache, f))

    print(f"{os.path.basename(a.video)}（{'正面' if a.view == 'face' else '後方'}・{'右打ち' if a.hand == 'R' else '左打ち'}）")
    d = pose.extract(a.video, cache, use_rtm=not a.no_rtm)
    t, P, fps = d["t"], d["P"], float(d["fps"])
    sm = cfg["smoothing"]
    xy, low, hw = ph.clean(t, P, cfg["visibility_min"], sm["median_frames"], sm["average_seconds"])
    v_guess = ph.detect_view(xy)
    if v_guess and v_guess != a.view:
        print(f"  注意：骨格の形からは「{'正面' if v_guess == 'face' else '後方'}」に見えます。--view を確認してください")
    auto = ph.phases(t, xy, a.slow)
    idx = {"adr": a.adr if a.adr is not None else auto["adr"], "top": a.top if a.top is not None else auto["top"],
           "imp": a.imp if a.imp is not None else auto["imp"]}
    for k_ in idx:
        idx[k_] = int(np.clip(idx[k_], 0, len(t) - 1))
    src = {k_: ("手動" if getattr(a, k_) is not None else "自動") for k_ in idx}
    if not auto["valid"] and all(s == "自動" for s in src.values()):
        print("  注意：局面の自動検出が不確かです。グラフを見て --adr/--top/--imp で指定してください")
    print("  局面：" + "  ".join(f"{PH_NAMES[k_]} #{idx[k_]}（{t[idx[k_]]:.2f}秒・{src[k_]}）" for k_ in idx))

    S, info, used, pel, sh, head = compute(xy, low, P, a.view, a.hand, idx)
    rows = summarize(S, info, used, low, a.view, idx, cfg)

    # tables
    cols = ["指標", "単位", "アドレス", "トップ", "インパクト", "変化（トップ）", "変化（インパクト）", "判定（トップ）", "判定（インパクト）", "判定（仮・総合）", "判定に使った値（トップ／インパクト）", "低信頼の局面", "説明"]
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lowfrac = {name: round(float(low[:, j].any(axis=1).mean() * 100), 1) for name, j in used.items()}
    summary = {"video": os.path.basename(a.video), "view": a.view, "hand": a.hand, "slow": a.slow, "fps": fps,
               "frames": len(t), "rtm": bool(d["rtm"]),
               "phases": {k_: {"frame": idx[k_], "time": round(float(t[idx[k_]]), 3), "source": src[k_]} for k_ in idx},
               "auto_phases_valid": auto["valid"], "view_guess": v_guess, "reference": info,
               "smoothing": f"信頼度 {cfg['visibility_min']} 未満の点は除外して前後から直線補間 → {sm['median_frames']}コマの中央値 → 前後{hw}コマの移動平均",
               "low_confidence_percent_of_frames": lowfrac, "thresholds": cfg["thresholds"],
               "metrics": [{k_: v for k_, v in r.items()} for r in rows]}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(os.path.join(out, "frames.csv"), "w", newline="", encoding="utf-8-sig") as f:
        keys = list(S.keys())
        w = csv.writer(f)
        w.writerow(["コマ", "時間（秒）", "局面"] + keys + [f"低信頼_{n}" for n in used])
        inv = {v: PH_NAMES[k_] for k_, v in idx.items()}
        for i in range(len(t)):
            w.writerow([i, round(float(t[i]), 3), inv.get(i, "")] + [round(float(S[k_][i]), 2) for k_ in keys]
                       + [int(low[i, j].any()) for j in used.values()])

    print("  グラフを作成中…")
    graphs(os.path.join(out, "graphs.png"), t, S, low, used, idx, a.view, info)
    print("  動画を作成中…")
    annotate_video(a.video, os.path.join(out, "annotated.mp4"), xy, low, idx, a.view, S, rows, pel, sh, head, fps, d["W"], d["H"])

    print()
    for r in rows:
        if r["単位"] == "px":
            continue
        print(f"  {r['指標']}: アドレス {r['アドレス']:+.1f} / トップ {r['トップ']:+.1f} / インパクト {r['インパクト']:+.1f} {r['単位']}"
              f" → トップ：{r['判定（トップ）']}／インパクト：{r['判定（インパクト）']}" + (f"（低信頼：{r['低信頼の局面']}）" if r["低信頼の局面"] else ""))
    print(f"\n  → {out}")


if __name__ == "__main__":
    main()
