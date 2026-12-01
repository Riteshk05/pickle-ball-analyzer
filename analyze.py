#!/usr/bin/env python3
"""
Pickleball Shot Accuracy Analyser  (classical CV, CPU only)

    python analyze.py game.mp4 --corners "x1,y1,x2,y2,x3,y3,x4,y4" --out results/

Corners = the 4 outer court corners in the ORIGINAL video frame, in this order:
    far-left, far-right, near-right, near-left        (use pick_corners.py to click them)

Outputs: report.html, report.json, annotated.mp4
"""
import argparse, json, math, os, sys, html
import cv2
import numpy as np
try:
    import calib as CAL
    import arcs as ARC
except Exception:   # optional: physics validation needs calib.py and arcs.py next to this file
    CAL = ARC = None


def savgol_filter(x, window=5, poly=2, axis=0):
    """Savitzky-Golay smoothing, window 5 / order 2, same as scipy's default mode ('interp'). NumPy only."""
    if window != 5 or poly != 2:
        raise ValueError("only window=5, poly=2 is implemented")
    x = np.moveaxis(np.asarray(x, float), axis, 0)
    n = len(x)
    if n < 5:
        return np.moveaxis(x, 0, axis)
    flat = x.reshape(n, -1)
    y = flat.copy()
    c = np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0
    y[2:n - 2] = sum(c[k] * flat[k:n - 4 + k] for k in range(5))
    t = np.arange(5.0)
    V = np.vander(t, 3)
    for sl, pos in ((slice(0, 5), (0.0, 1.0)), (slice(n - 5, n), (3.0, 4.0))):
        coef, *_ = np.linalg.lstsq(V, flat[sl], rcond=None)
        vals = np.vander(np.array(pos), 3) @ coef
        if pos[0] == 0.0:
            y[0], y[1] = vals[0], vals[1]
        else:
            y[n - 2], y[n - 1] = vals[0], vals[1]
    return np.moveaxis(y.reshape(x.shape), 0, axis)


def find_peaks(x, distance=None):
    """Local maxima (plateaus -> middle), optionally thinned so peaks are at least `distance` apart. NumPy only."""
    x = np.asarray(x, float)
    n = len(x)
    peaks = []
    i, imax = 1, n - 1
    while i < imax:
        if x[i - 1] < x[i]:
            ahead = i + 1
            while ahead < imax and x[ahead] == x[i]:
                ahead += 1
            if x[ahead] < x[i]:
                peaks.append((i + ahead - 1) // 2)
                i = ahead
        i += 1
    peaks = np.array(peaks, dtype=int)
    if distance is not None and len(peaks) > 1:
        d = int(math.ceil(distance))
        keep = np.ones(len(peaks), bool)
        order = np.argsort(x[peaks], kind="stable")
        for idx in range(len(peaks) - 1, -1, -1):
            j = order[idx]
            if not keep[j]:
                continue
            k = j - 1
            while k >= 0 and peaks[j] - peaks[k] < d:
                keep[k] = False; k -= 1
            k = j + 1
            while k < len(peaks) and peaks[k] - peaks[j] < d:
                keep[k] = False; k += 1
        peaks = peaks[keep]
    return peaks, {}

COURT_W, COURT_L, NET_Y, KITCHEN_D, NET_H = 20.0, 44.0, 22.0, 7.0, 3.0
COURT_PTS = np.float32([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]])


# ----------------------------------------------------------------- geometry
def parse_corners(s):
    v = [float(x) for x in s.replace(";", ",").split(",") if x.strip()]
    if len(v) != 8:
        sys.exit("--corners needs 8 numbers: far-left, far-right, near-right, near-left (x,y each)")
    return np.float32(v).reshape(4, 2)


def to_court(H, x, y):
    p = cv2.perspectiveTransform(np.float32([[[x, y]]]), H)[0, 0]
    return float(p[0]), float(p[1])


def to_img(Hinv, cx, cy):
    p = cv2.perspectiveTransform(np.float32([[[cx, cy]]]), Hinv)[0, 0]
    return float(p[0]), float(p[1])


# ----------------------------------------------------------------- tracking
class Trk:
    __slots__ = ("pts", "miss", "v")

    def __init__(s, f, x, y):
        s.pts = [(f, x, y)]; s.miss = 0; s.v = None

    def pred(s, f):
        pf, px, py = s.pts[-1]
        if s.v is None:
            return px, py
        d = f - pf
        return px + s.v[0] * d, py + s.v[1] * d

    def add(s, f, x, y):
        pf, px, py = s.pts[-1]
        d = max(1, f - pf)
        nv = ((x - px) / d, (y - py) / d)
        s.v = nv if s.v is None else (0.5 * s.v[0] + 0.5 * nv[0], 0.5 * s.v[1] + 0.5 * nv[1])
        s.pts.append((f, x, y)); s.miss = 0


def pass1(args, corners_img):
    """Read video once: find ball candidates, link them into tracklets, record player-sized blobs."""
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, args.proc_width / W0)
    W, Hh = int(round(W0 * scale)), int(round(H0 * scale))
    max_frames = int(args.max_seconds * fps) if args.max_seconds else 10 ** 9
    ball_px = args.ball_px or max(4.0, 0.0075 * W)
    nom = math.pi * (ball_px / 2) ** 2

    bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=28, detectShadows=False)
    hsv_rng = None
    if args.ball_hsv:
        v = [int(x) for x in args.ball_hsv.split(",")]
        hsv_rng = (np.array(v[:3], np.uint8), np.array(v[3:], np.uint8))

    active, done, boxes = [], [], {}
    gap_ok = int(0.15 * fps) + 1
    max_step = 0.07 * W
    f = 0
    while f < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, (W, Hh), interpolation=cv2.INTER_AREA)
        fg = bg.apply(frame)
        if f < 10:
            f += 1
            continue
        fg = cv2.medianBlur(fg, 3)
        colmask = None
        if hsv_rng:
            colmask = cv2.dilate(cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), *hsv_rng), np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands, big = [], []
        for c in cnts:
            if cv2.contourArea(c) > 25 * nom:
                x, y, w, h = cv2.boundingRect(c)
                if h >= 0.8 * w and h > 4 * ball_px:
                    big.append((x, y, w, h))
        if colmask is not None:
            # colour route: ball-coloured blobs inside/near anything that moves (also finds the ball in front of a player)
            raw = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), *hsv_rng)
            raw = cv2.bitwise_and(raw, cv2.dilate(fg, np.ones((7, 7), np.uint8)))
            cnts, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            m = cv2.moments(c)
            a = m["m00"]
            if a < 0.25 * nom:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if a > 8 * nom:
                continue
            if max(w, h) / max(1, min(w, h)) > 4.5 or a / (w * h) < 0.3:
                continue
            cx, cy = m["m10"] / a, m["m01"] / a
            per = cv2.arcLength(c, True) or 1.0
            score = abs(math.log(a / nom + 1e-6)) - 1.5 * min(1.0, 4 * math.pi * a / per ** 2)
            cands.append((score, cx, cy))
        cands.sort()
        cands = cands[:20]
        boxes[f] = big
        if getattr(args, 'cand_log', None) is not None:
            args.cand_log[f] = [(c[1], c[2]) for c in cands]

        # greedy association with constant-velocity prediction
        pairs = []
        for ti, t in enumerate(active):
            px, py = t.pred(f)
            d = f - t.pts[-1][0]
            gate = max_step if t.v is None else 8 * d + 0.6 * math.hypot(*t.v) * d
            for ci, (_, cx, cy) in enumerate(cands):
                dist = math.hypot(cx - px, cy - py)
                if dist <= gate:
                    pairs.append((dist, ti, ci))
        pairs.sort()
        used_t, used_c = set(), set()
        for dist, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti); used_c.add(ci)
            active[ti].add(f, cands[ci][1], cands[ci][2])
        keep = []
        for ti, t in enumerate(active):
            if ti not in used_t:
                t.miss += 1
            if t.miss > gap_ok:
                if len(t.pts) >= 4:
                    done.append(t)
            else:
                keep.append(t)
        active = keep
        if len(active) < 400:
            for ci, (_, cx, cy) in enumerate(cands):
                if ci not in used_c:
                    active.append(Trk(f, cx, cy))
        f += 1
        if args.verbose and f % 300 == 0:
            print(f"  pass1: {f} frames", file=sys.stderr)
    cap.release()
    done.extend(t for t in active if len(t.pts) >= 4)

    # keep long, moving tracklets; resolve overlaps by length
    good = []
    for t in done:
        if len(t.pts) < 8:
            continue
        pl = sum(math.hypot(t.pts[i + 1][1] - t.pts[i][1], t.pts[i + 1][2] - t.pts[i][2]) for i in range(len(t.pts) - 1))
        if pl >= 0.08 * W:
            good.append(t)
    good.sort(key=lambda t: -len(t.pts))
    ball = {}
    for t in good:
        fr = [p[0] for p in t.pts]
        if sum(1 for q in fr if q in ball) > 0.3 * len(fr):
            continue
        for q, x, y in t.pts:
            ball.setdefault(q, (x, y))
    meta = dict(fps=fps, W0=W0, H0=H0, W=W, H=Hh, scale=scale, nframes=f, ball_px=ball_px)
    return meta, ball, boxes


def court_roi(corners_img, W, Hh):
    """Region where the ball can plausibly be: the court plus margins (air above far end, run-off beyond lines)."""
    fl, fr, nr, nl = [np.array(c, float) for c in corners_img]
    wid = np.linalg.norm(nr - nl)
    pts = [fl + [-0.10 * wid, -0.30 * wid], fr + [0.10 * wid, -0.30 * wid],
           fr + [0.16 * wid, 0.0], nr + [0.10 * wid, 0.10 * wid], nl + [-0.10 * wid, 0.10 * wid], fl + [-0.16 * wid, 0.0]]
    m = np.zeros((Hh, W), np.uint8)
    cv2.fillPoly(m, [np.int32(pts)], 255)
    return m


def pass1_color(args, corners_img):
    """Colour-first ball tracker for broadcast footage. Works on the original resolution; optional frame segments."""
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, Hh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    v = [int(x) for x in args.ball_hsv.split(",")]
    lo, hi = np.array(v[:3], np.uint8), np.array(v[3:], np.uint8)
    ball_px = args.ball_px or max(5.0, 0.007 * W)
    nom = math.pi * (ball_px / 2) ** 2
    roi = court_roi(corners_img, W, Hh)
    segs = [[int(a), int(b)] for a, b in json.load(open(args.segments))] if getattr(args, "segments", None) else [[0, nfr]]
    if args.max_seconds:
        segs = [[a, min(b, int(args.max_seconds * fps))] for a, b in segs if a < args.max_seconds * fps]
    gap_ok = int(0.25 * fps) + 1
    max_step = 0.08 * W
    ball, boxes, all_done = {}, {}, []
    kern = np.ones((3, 3), np.uint8)
    cand_log = getattr(args, "cand_log", None)
    nproc = 0
    for (a, b) in segs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=30, detectShadows=False)
        heat = np.zeros((Hh // 8 + 1, W // 8 + 1), np.float32)
        active, done = [], []
        for f in range(a, b):
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (W // 2, Hh // 2), interpolation=cv2.INTER_AREA)
            fg = bg.apply(small)
            if f - a < 8:
                continue
            fg = cv2.medianBlur(fg, 3)
            cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            big = []
            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                if cv2.contourArea(c) > 90 and h >= 1.2 * w and h > 14:
                    big.append((2 * x, 2 * y, 2 * w, 2 * h))
            boxes[f] = big
            m = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), lo, hi)
            m = cv2.bitwise_and(m, roi)
            n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
            heat *= 0.97
            raw = []
            for i in range(1, n):
                ar = st[i, 4]
                if ar < 0.2 * nom or ar > 5 * nom:
                    continue
                w, h = st[i, 2], st[i, 3]
                if max(w, h) / max(1, min(w, h)) > 3.4:
                    continue
                raw.append((float(cen[i][0]), float(cen[i][1]), float(ar)))
            cands = []
            for (cx, cy, ar) in raw:
                gx, gy = int(cx // 8), int(cy // 8)
                if heat[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2].max() < 10:
                    cands.append((abs(math.log(ar / nom)), cx, cy))
            for (cx, cy, ar) in raw:
                heat[int(cy // 8), int(cx // 8)] += 1.0
            cands.sort()
            cands = cands[:12]
            if cand_log is not None:
                cand_log[f] = [(c[1], c[2]) for c in cands]
            pairs = []
            for ti, t in enumerate(active):
                px, py = t.pred(f)
                d = f - t.pts[-1][0]
                gate = max_step if t.v is None else 10 * d + 0.5 * math.hypot(*t.v) * d
                for ci, (_, cx, cy) in enumerate(cands):
                    dist = math.hypot(cx - px, cy - py)
                    if dist <= gate:
                        pairs.append((dist, ti, ci))
            pairs.sort()
            ut, uc = set(), set()
            for dist, ti, ci in pairs:
                if ti in ut or ci in uc:
                    continue
                ut.add(ti); uc.add(ci)
                active[ti].add(f, cands[ci][1], cands[ci][2])
            keep = []
            for ti, t in enumerate(active):
                if ti not in ut:
                    t.miss += 1
                if t.miss > gap_ok:
                    if len(t.pts) >= 4:
                        done.append(t)
                else:
                    keep.append(t)
            active = keep
            if len(active) < 300:
                for ci, (_, cx, cy) in enumerate(cands):
                    if ci not in uc:
                        active.append(Trk(f, cx, cy))
            nproc += 1
            if args.verbose and nproc % 600 == 0:
                print(f"  pass1: {nproc} frames processed (at {f / fps:.0f}s)", file=sys.stderr, flush=True)
        done.extend(t for t in active if len(t.pts) >= 4)
        all_done.extend(done)
    cap.release()
    good = []
    for t in all_done:
        if len(t.pts) < 6:
            continue
        pl = sum(math.hypot(t.pts[i + 1][1] - t.pts[i][1], t.pts[i + 1][2] - t.pts[i][2]) for i in range(len(t.pts) - 1))
        if pl >= 0.05 * W:
            good.append(t)
    good.sort(key=lambda t: -len(t.pts))
    for t in good:
        fr = [p[0] for p in t.pts]
        if sum(1 for q in fr if q in ball) > 0.3 * len(fr):
            continue
        for q, x, y in t.pts:
            ball.setdefault(q, (x, y))
    meta = dict(fps=fps, W0=W, H0=Hh, W=W, H=Hh, scale=1.0, nframes=nfr, ball_px=ball_px, segments=segs)
    return meta, ball, boxes


# ----------------------------------------------------------------- events
def segments_from_ball(ball, fps):
    """Interpolate short gaps, split on long gaps, group segments into rallies (gap > 1 s)."""
    frames = sorted(ball)
    fill = int(0.3 * fps)
    segs, cur = [], []
    for fr in frames:
        if cur and fr - cur[-1][0] > fill:
            segs.append(cur); cur = []
        if cur and fr - cur[-1][0] > 1:
            f0, x0, y0 = cur[-1]; x1, y1 = ball[fr]
            for q in range(f0 + 1, fr):
                a = (q - f0) / (fr - f0)
                cur.append((q, x0 + a * (x1 - x0), y0 + a * (y1 - y0)))
        cur.append((fr, *ball[fr]))
        if len(cur) == 0:
            continue
    if cur:
        segs.append(cur)
    segs = [np.array(s, float) for s in segs if len(s) >= 10]
    rallies, grp = [], []
    for s in segs:
        if grp and s[0, 0] - grp[-1][-1, 0] > 1.0 * fps:
            rallies.append(grp); grp = []
        grp.append(s)
    if grp:
        rallies.append(grp)
    return rallies


def refine_kink(seg, i):
    """Intersect quadratic fits before/after the kink -> sub-frame contact point (pixels)."""
    n = len(seg); f = seg[:, 0]
    a0, a1, b0, b1 = max(0, i - 5), i + 1, i, min(n, i + 6)
    if a1 - a0 < 4 or b1 - b0 < 4:
        return seg[i, 1], seg[i, 2]
    try:
        cyb = np.polyfit(f[a0:a1], seg[a0:a1, 2], 2); cya = np.polyfit(f[b0:b1], seg[b0:b1, 2], 2)
        roots = np.roots(cyb - cya)
        roots = [r.real for r in roots if abs(r.imag) < 1e-6 and abs(r.real - f[i]) <= 2.5]
        if not roots:
            return seg[i, 1], seg[i, 2]
        t = min(roots, key=lambda r: abs(r - f[i]))
        cxb = np.polyfit(f[a0:a1], seg[a0:a1, 1], 1); cxa = np.polyfit(f[b0:b1], seg[b0:b1, 1], 1)
        return 0.5 * (np.polyval(cxb, t) + np.polyval(cxa, t)), 0.5 * (np.polyval(cyb, t) + np.polyval(cya, t))
    except Exception:
        return seg[i, 1], seg[i, 2]


def near_player(boxes, f, x, y):
    for q in range(int(f) - 2, int(f) + 3):
        for (bx, by, bw, bh) in boxes.get(q, []):
            if bx - 0.4 * bw <= x <= bx + 1.4 * bw and by - 0.3 * bh <= y <= by + 0.72 * bh:
                return True
    return False


def detect_events(seg, fps, boxes, H, min_dv):
    n = len(seg)
    P = seg[:, 1:3].copy()
    if n >= 9:
        P = savgol_filter(P, 5, 2, axis=0)
    k = 3
    dv = np.zeros(n); spd = np.zeros(n); dvy = np.zeros(n); dvx = np.zeros(n)
    for i in range(k, n - k):
        vb = (P[i] - P[i - k]) / k; va = (P[i + k] - P[i]) / k
        d = va - vb
        dv[i] = math.hypot(*d); spd[i] = math.hypot(*vb); dvx[i], dvy[i] = d
    peaks, _ = find_peaks(dv, distance=max(3, int(0.12 * fps)))
    ev = []
    for i in peaks:
        if dv[i] < max(min_dv, 0.35 * spd[i]):
            continue
        px, py = refine_kink(seg, i)
        f = seg[i, 0]
        if near_player(boxes, f, px, py):
            kind = "hit"
        elif dvy[i] < 0:
            kind = "bounce"
        else:
            continue
        e = dict(frame=int(round(f)), t=float(f / fps), px=float(px), py=float(py), kind=kind, dvy=float(dvy[i]))
        if kind == "bounce":
            e["cx"], e["cy"] = to_court(H, px, py)
        ev.append(e)
    return ev


def fix_events(events, H, window=0.5):
    """A player-sized blob can hide a bounce (ball behind a player in the image). Contacts closer than `window`
    seconds form a cluster: bounce first (upward kink), then the return hit. A lone contact keeps its label."""
    events = sorted(events, key=lambda e: e["t"])
    out, i = [], 0
    while i < len(events):
        j = i
        while j + 1 < len(events) and events[j + 1]["t"] - events[j]["t"] < window:
            j += 1
        cl = events[i:j + 1]
        if len(cl) >= 2 and cl[0]["dvy"] < 0:
            cl[0]["kind"] = "bounce"
            cl[0]["cx"], cl[0]["cy"] = to_court(H, cl[0]["px"], cl[0]["py"])
            for e in cl[1:]:
                e["kind"] = "hit"; e.pop("cx", None); e.pop("cy", None)
        out += cl
        i = j + 1
    return out


def near_player_wide(boxes, f, x, y):
    """True if (x, y) is within reach of a player: body box widened sideways for the arms and racket."""
    for q in range(int(f) - 2, int(f) + 3):
        for (bx, by, bw, bh) in boxes.get(q, []):
            if bx - 1.0 * bw <= x <= bx + 2.0 * bw and by - 0.4 * bh <= y <= by + 0.80 * bh:
                return True
    return False


def events_validated(grp, ball, boxes, H, Hinv, Mh, fps, min_dv):
    """Kink candidates from the 2D track, each confirmed (or rejected) by the pinned ground-contact physics test."""
    cands = []
    for seg in grp:
        cands += detect_events(seg, fps, boxes, H, min_dv)
    out = []
    for e in sorted(cands, key=lambda c: c["frame"]):
        v = ARC.validate_bounce(ball, Mh, e["frame"], fps)
        if v["ok"]:
            gx, gy = to_img(Hinv, v["cx"], v["cy"])
            if near_player_wide(boxes, e["frame"], gx, gy):
                v = dict(v, ok=False, reason="contact at a player's body/racket")
        if v["ok"]:
            px, py = to_img(Hinv, v["cx"], v["cy"])
            out.append(dict(frame=int(round(v["t"] * fps)), t=v["t"], px=px, py=py, kind="bounce", cx=v["cx"], cy=v["cy"],
                            rms=v["rms"], sided=v["sided"], dvy=e.get("dvy", 0.0)))
        elif e["kind"] == "hit":
            e = dict(e); e.pop("cx", None); e.pop("cy", None); out.append(e)
    # merge duplicate bounces (same contact seen by two candidates)
    out.sort(key=lambda e: e["t"]); merged = []
    for e in out:
        if merged and e["kind"] == "bounce" and merged[-1]["kind"] == "bounce" and e["t"] - merged[-1]["t"] < 0.22:
            if e["rms"] < merged[-1]["rms"]:
                merged[-1] = e
            continue
        merged.append(e)
    return merged


# ----------------------------------------------------------------- rules / analysis
def judge(cx, cy, tol=0.1):
    margin = min(cx, COURT_W - cx, cy, COURT_L - cy)
    return margin >= -tol, margin


def make_shot(e):
    cx, cy = e["cx"], e["cy"]
    inside, margin = judge(cx, cy)
    half = "far" if cy < NET_Y else "near"
    hitter = "near" if half == "far" else "far"
    d = abs(cy - NET_Y)
    if not inside:
        zone = "out"
        kind = "long" if (cy < 0 or cy > COURT_L) else "wide"
    else:
        zone = "kitchen" if d <= KITCHEN_D else ("deep" if d >= NET_Y - 7 else "mid")
        kind = None
    return dict(t=e["t"], frame=e["frame"], px=e["px"], py=e["py"], x=cx, y=cy, half=half, hitter=hitter,
                rms=e.get("rms"), sided=e.get("sided"),
                inside=inside, margin=margin, zone=zone, out_kind=kind, close=bool(inside and margin < 0.8))


def net_band(Hinv):
    A = np.array(to_img(Hinv, 0, NET_Y)); B = np.array(to_img(Hinv, COURT_W, NET_Y))
    nh = NET_H * np.linalg.norm(B - A) / COURT_W * 1.1
    return np.float32([A, B, [B[0], B[1] - nh], [A[0], A[1] - nh]]), nh


_FPS = [30.0]


def tail_t(frame):
    return frame / _FPS[0]


def analyse_rally(events, last_ball_px, band, nh, tail=None):
    shots, last, hit_between, ended = [], None, False, None
    evs = list(events)
    for idx, e in enumerate(evs):
        if e["kind"] == "hit":
            hit_between = True
            continue
        s = make_shot(e)
        # ball dying at the base of the net: bounce(s) within ~1.3 ft of the net line after a return
        if last is not None and abs(s["y"] - NET_Y) < 1.3:
            rest = [x for x in evs[idx + 1:] if x["kind"] == "bounce"]
            if all(abs(x["cy"] - NET_Y) < 1.3 for x in rest[:1]):
                ended = dict(loser=last["half"], reason="Hit into the net",
                             detail="Ball dropped at the base of the net after the return.")
                break
        if last is not None and s["half"] == last["half"]:
            if hit_between and abs(s["y"] - NET_Y) < 6:
                shots.append(s)
                ended = dict(loser=s["half"], reason="Hit into the net", detail="Ball fell back on the hitter's own side near the net.")
            else:
                ended = dict(loser=s["half"], reason="Double bounce / missed return",
                             detail="Ball bounced twice on the same side before being returned.")
            break
        shots.append(s)
        if not s["inside"]:
            ended = dict(loser=s["hitter"], reason=f"Hit {s['out_kind']} (out)",
                         detail=f"Landed {abs(s['margin']):.1f} ft outside the {'baseline' if s['out_kind']=='long' else 'sideline'}.")
            break
        last = s; hit_between = False
    if ended is None and tail is not None:
        # track ended with the ball already beyond a boundary line (airborne points project too FAR from the camera,
        # so a point already past the line means the real landing is even further out) -> estimated "out"
        fr, px, py, cx, cy = tail
        if cy > COURT_L + 1.5 or cy < -1.5 or cx < -1.5 or cx > COURT_W + 1.5:
            s = make_shot(dict(t=tail_t(fr), frame=fr, px=px, py=py, cx=cx, cy=cy))
            s["inferred"] = True
            shots.append(s)
            ended = dict(loser=s["hitter"], reason=f"Hit {s['out_kind']} (out)",
                         detail="Ball left the court past the " + ("baseline" if s["out_kind"] == "long" else "sideline") + " (landing point estimated, ball left the tracked area).")
    if ended is None and shots:
        s = shots[-1]
        in_net = False
        if last_ball_px is not None:
            in_net = cv2.pointPolygonTest(band.reshape(-1, 1, 2), (float(last_ball_px[0]), float(last_ball_px[1])), True) >= -0.25 * nh
        if hit_between and in_net:
            ended = dict(loser=s["half"], reason="Hit into the net", detail="Ball track ended at the net after the last return.")
        else:
            ended = dict(loser=s["half"], reason="Unclear ending (winner or missed return)",
                         detail="Last in-court landing was not returned. Could be an opponent winner or a missed shot.")
    return shots, ended


def spread(shots):
    pts = np.array([[s["x"], s["y"]] for s in shots if s["inside"]])
    if len(pts) < 3:
        return 2.0
    return float(np.sqrt(((pts - pts.mean(0)) ** 2).sum(1).mean()))


def advise(s, margin_ft):
    """Return (text, target(x,y) or None). Target is on the opponent half of the shot's hitter."""
    far_target = s["hitter"] == "near"
    deep_y = margin_ft if far_target else COURT_L - margin_ft
    kit_y = NET_Y - 3.5 if far_target else NET_Y + 3.5
    tx = min(max(s["x"], 4.0), COURT_W - 4.0)
    d = abs(s["y"] - NET_Y)
    if not s["inside"]:
        if s["out_kind"] == "long":
            return (f"Long by {abs(s['margin']):.1f} ft. Better: same shot with more arc or less pace, aimed about {margin_ft:.0f} ft inside the baseline.", (tx, deep_y))
        return (f"Wide by {abs(s['margin']):.1f} ft. Better: aim at least {margin_ft/2+1:.0f} ft inside the sideline, or go crosscourt where the court is longer.", (min(max(s["x"], 3.5), COURT_W - 3.5), s["y"]))
    if s["zone"] == "mid":
        if d < 11:
            return ("Landed mid-court, an attackable ball. Better: soft drop into the kitchen.", (tx, kit_y))
        return ("Landed mid-court, an attackable ball. Better: drive it deep to the baseline.", (tx, deep_y))
    if s["close"]:
        return (f"In, but only {s['margin']:.1f} ft from the line. Risky; aim a bit more toward the middle.", (tx, deep_y if s["zone"] == "deep" else kit_y))
    return (f"Good placement ({s['zone']}).", None)


def build_stats(all_shots, rallies_out):
    st = {}
    for side in ("near", "far"):
        sh = [s for s in all_shots if s["hitter"] == side]
        n = len(sh); nin = sum(s["inside"] for s in sh)
        z = {k: sum(1 for s in sh if s["zone"] == k) for k in ("kitchen", "deep", "mid", "out")}
        qual = (z["kitchen"] + z["deep"] + 0.5 * z["mid"]) / n * 100 if n else None
        losses = {}
        for r in rallies_out:
            if r["loser"] == side:
                losses[r["reason"]] = losses.get(r["reason"], 0) + 1
        st[side] = dict(shots=n, in_bounds=nin, accuracy_pct=round(100 * nin / n, 1) if n else None,
                        placement_score=round(qual, 1) if qual is not None else None, zones=z,
                        points_lost=sum(losses.values()), loss_reasons=losses,
                        avg_margin_ft=round(float(np.mean([s["margin"] for s in sh if s["inside"]])), 2) if nin else None)
    n = len(all_shots); nin = sum(s["inside"] for s in all_shots)
    st["overall"] = dict(shots=n, in_bounds=nin, accuracy_pct=round(100 * nin / n, 1) if n else None)
    return st


# ----------------------------------------------------------------- report
def court_svg(shots, with_arrows=True):
    S = 11.0; ox, oy = 7 * S, 9 * S
    X = lambda x: ox + x * S
    Y = lambda y: oy + y * S
    w, h = (COURT_W + 14) * S, (COURT_L + 18) * S
    o = [f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" class="court" role="img" aria-label="Court map of shot landings">',
         f'<rect x="0" y="0" width="{w:.0f}" height="{h:.0f}" class="surround"/>',
         f'<rect x="{X(0)}" y="{Y(0)}" width="{COURT_W*S}" height="{COURT_L*S}" class="floor"/>',
         f'<rect x="{X(0)}" y="{Y(0)}" width="{COURT_W*S}" height="{COURT_L*S}" class="line" fill="none"/>']
    for yy in (NET_Y - KITCHEN_D, NET_Y + KITCHEN_D):
        o.append(f'<line x1="{X(0)}" x2="{X(COURT_W)}" y1="{Y(yy)}" y2="{Y(yy)}" class="line"/>')
    for y0, y1 in ((0, NET_Y - KITCHEN_D), (NET_Y + KITCHEN_D, COURT_L)):
        o.append(f'<line x1="{X(10)}" x2="{X(10)}" y1="{Y(y0)}" y2="{Y(y1)}" class="line"/>')
    o.append(f'<line x1="{X(-1)}" x2="{X(COURT_W+1)}" y1="{Y(NET_Y)}" y2="{Y(NET_Y)}" class="net"/>')
    o.append(f'<text x="{X(10)}" y="{Y(-3.5)}" class="lbl" text-anchor="middle">far side</text>')
    o.append(f'<text x="{X(10)}" y="{Y(COURT_L+5.5)}" class="lbl" text-anchor="middle">near side</text>')
    if with_arrows:
        o.append('<defs><marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 z" class="tgt"/></marker></defs>')
    for s in shots:
        cls = "out" if not s["inside"] else ("close" if s["close"] else ("mid" if s["zone"] == "mid" else "good"))
        if with_arrows and s.get("target"):
            tx, ty = s["target"]
            o.append(f'<line x1="{X(s["x"]):.1f}" y1="{Y(s["y"]):.1f}" x2="{X(tx):.1f}" y2="{Y(ty):.1f}" class="arrow" marker-end="url(#ar)"/>')
        o.append(f'<circle cx="{X(s["x"]):.1f}" cy="{Y(s["y"]):.1f}" r="4.2" class="dot {cls}"><title>t={s["t"]:.1f}s  ({s["x"]:.1f}, {s["y"]:.1f}) ft  {s["zone"]}</title></circle>')
    o.append("</svg>")
    return "".join(o)


CSS = """
:root{--bg:#fafaf7;--fg:#1c1c1a;--mut:#6b6b66;--card:#fff;--bd:#e3e3dc;--floor:#e9f1e6;--sur:#f3f3ee;--ln:#8a9a86;--good:#2f9e5b;--out:#d64545;--close:#e0a21b;--mid:#6c7bd9;--tgt:#1c1c1a}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ececE6;--mut:#9a9a92;--card:#1f1f1c;--bd:#33332f;--floor:#223025;--sur:#1a1a18;--ln:#5f7a63;--tgt:#ececE6}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1050px;margin:0 auto;padding:24px 16px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:30px 0 10px}
.sub{color:var(--mut);margin:0 0 18px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:14px 16px}.big{font-size:34px;font-weight:650;line-height:1.1}
.mut{color:var(--mut);font-size:13px}.two{display:grid;grid-template-columns:minmax(260px,340px) 1fr;gap:20px;align-items:start}
@media(max-width:760px){.two{grid-template-columns:1fr}}
.court{width:100%;height:auto;border:1px solid var(--bd);border-radius:12px}.surround{fill:var(--sur)}.floor{fill:var(--floor)}.line{stroke:var(--ln);stroke-width:1.6}
.net{stroke:var(--fg);stroke-width:3}.lbl{fill:var(--mut);font-size:11px}.dot{stroke:var(--card);stroke-width:1.2}.dot.good{fill:var(--good)}.dot.out{fill:var(--out)}.dot.close{fill:var(--close)}.dot.mid{fill:var(--mid)}
.arrow{stroke:var(--tgt);stroke-width:1.3;stroke-dasharray:4 3;opacity:.75}.tgt{fill:var(--tgt)}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--bd);vertical-align:top}th{color:var(--mut);font-weight:500}
.tag{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid var(--bd)}.legend span{margin-right:14px;font-size:13px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
.note{font-size:13px;color:var(--mut);border-left:3px solid var(--bd);padding:2px 12px;margin-top:22px}
"""


def side_name(s):
    return "Near-side player" if s == "near" else "Far-side player"


def build_html(res):
    st = res["stats"]; shots = res["shots"]; rallies = res["rallies"]
    pct = lambda v: "n/a" if v is None else f"{v:.0f}%"
    h = [f"<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Pickleball shot report</title><style>{CSS}</style><main>",
         "<h1>Pickleball shot report</h1>",
         f"<p class='sub'>{res['meta']['seconds']:.0f}s analysed, {st['overall']['shots']} landings tracked, {len(rallies)} rallies. Heuristic analysis from one camera; calls within about 1 ft of a line are uncertain. {html.escape(res['meta'].get('note',''))}</p>",
         "<div class='grid'>",
         f"<div class='card'><div class='mut'>Overall in-bounds accuracy</div><div class='big'>{pct(st['overall']['accuracy_pct'])}</div><div class='mut'>{st['overall']['in_bounds']} of {st['overall']['shots']} shots landed in</div></div>"]
    for side in ("near", "far"):
        s = st[side]
        h.append(f"<div class='card'><div class='mut'>{side_name(side)}</div><div class='big'>{pct(s['accuracy_pct'])}</div>"
                 f"<div class='mut'>{s['in_bounds']}/{s['shots']} in &middot; placement score {pct(s['placement_score'])} &middot; points lost {s['points_lost']}</div></div>")
    h.append("</div>")
    h.append("<h2>Where the shots landed, and the better option</h2><div class='two'><div>" + court_svg(shots) + "</div><div>")
    h.append("<p class='legend'><span><i style='background:var(--good)'></i>in, good</span><span><i style='background:var(--mid)'></i>mid-court</span><span><i style='background:var(--close)'></i>in, near line</span><span><i style='background:var(--out)'></i>out</span></p>")
    h.append("<p class='mut'>Dashed arrows point from where the ball landed to a safer target for the same shot.</p>")
    for side in ("near", "far"):
        s = st[side]
        if not s["shots"]:
            continue
        z = s["zones"]
        h.append(f"<div class='card' style='margin-bottom:10px'><b>{side_name(side)}</b><br>Kitchen {z['kitchen']} &middot; Deep {z['deep']} &middot; Mid-court {z['mid']} &middot; Out {z['out']}<br><span class='mut'>{res['coaching'][side]}</span></div>")
    h.append("</div></div>")
    h.append("<h2>Why points were lost</h2><table><tr><th>#</th><th>Time</th><th>Lost by</th><th>Reason</th><th>Detail</th></tr>")
    for r in rallies:
        h.append(f"<tr><td>{r['n']}</td><td>{r['t0']:.1f}s</td><td>{side_name(r['loser'])}</td><td>{html.escape(r['reason'])}</td><td class='mut'>{html.escape(r['detail'])}</td></tr>")
    h.append("</table>")
    h.append("<h2>Shot by shot</h2><table><tr><th>Time</th><th>Hit by</th><th>Landing (ft)</th><th>Result</th><th>Best option</th></tr>")
    for s in shots:
        res_txt = "OUT" if not s["inside"] else s["zone"]
        h.append(f"<tr><td>{s['t']:.1f}s</td><td>{side_name(s['hitter'])}</td><td>{s['x']:.1f}, {s['y']:.1f}</td><td><span class='tag'>{res_txt}</span></td><td>{html.escape(s['advice'])}</td></tr>")
    h.append("</table>")
    h.append("<p class='note'>Court coordinates: x 0-20 ft across, y 0-44 ft from the far baseline; net at y=22. Accuracy = shots landing in bounds / shots tracked. Placement score gives kitchen and deep landings full credit and mid-court half credit. Serve rules and kitchen-volley faults are not judged.</p>")
    h.append("</main></html>")
    return "".join(h)


def coaching_text(side, st, shots):
    s = st[side]
    if not s["shots"]:
        return "No tracked shots."
    sh = [x for x in shots if x["hitter"] == side]
    outs = [x for x in sh if not x["inside"]]
    longs = [x for x in outs if x["out_kind"] == "long"]
    parts = []
    if outs:
        kind = "long" if len(longs) >= len(outs) / 2 else "wide"
        avg = np.mean([abs(x["margin"]) for x in outs])
        parts.append(f"Most misses are {kind} (about {avg:.1f} ft past the line on average): add arc or shorten the target by about {max(2, math.ceil(avg + 1))} ft.")
    if s["zones"]["mid"] / s["shots"] > 0.3:
        parts.append("Many balls land mid-court, which opponents can attack: choose either a kitchen drop or a deep drive.")
    if not parts:
        parts.append("Placement is solid; keep targeting the deep corners and the kitchen.")
    return " ".join(parts)


# ----------------------------------------------------------------- annotate video
def annotate(args, meta, ball, events_img, shots, H, Hinv, out_path):
    cap = cv2.VideoCapture(args.video)
    W, Hh = meta["W"], meta["H"]
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), meta["fps"], (W, Hh))
    poly = np.int32([to_img(Hinv, *p) for p in COURT_PTS])
    marks = sorted(shots, key=lambda s: s["frame"])
    f = 0; trail = []
    while f < meta["nframes"]:
        ok, fr = cap.read()
        if not ok:
            break
        if meta["scale"] != 1.0:
            fr = cv2.resize(fr, (W, Hh), interpolation=cv2.INTER_AREA)
        cv2.polylines(fr, [poly], True, (80, 220, 120), 2)
        if f in ball:
            trail.append(ball[f])
        trail = trail[-14:]
        for i in range(1, len(trail)):
            cv2.line(fr, tuple(map(int, trail[i - 1])), tuple(map(int, trail[i])), (0, 255, 255), 2)
        seen = [s for s in marks if s["frame"] <= f]
        for s in seen[-6:]:
            col = (60, 60, 230) if not s["inside"] else (80, 200, 80)
            cv2.circle(fr, (int(s["px"]), int(s["py"])), 7, col, 2)
        for e in events_img:
            if e["kind"] == "hit" and 0 <= f - e["frame"] < 5:
                cv2.circle(fr, (int(e["px"]), int(e["py"])), 10, (255, 160, 40), 2)
        n = len(seen); nin = sum(s["inside"] for s in seen)
        cv2.rectangle(fr, (8, 8), (270, 62), (0, 0, 0), -1)
        cv2.putText(fr, f"In-bounds {nin}/{n}" + (f"  {100*nin/n:.0f}%" if n else ""), (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        if seen:
            s = seen[-1]
            cv2.putText(fr, ("OUT " if not s["inside"] else "IN  ") + s["zone"], (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (80, 80, 255) if not s["inside"] else (120, 230, 120), 2)
        vw.write(fr)
        f += 1
    vw.release(); cap.release()


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--corners", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--proc-width", type=int, default=1280, help="downscale width for processing (default 1280)")
    ap.add_argument("--ball-px", type=float, default=None, help="ball diameter in processed pixels (auto if omitted)")
    ap.add_argument("--ball-hsv", default=None, help="optional colour gate 'h1,s1,v1,h2,s2,v2' (OpenCV HSV)")
    ap.add_argument("--min-dv", type=float, default=3.0, help="min velocity change (px/frame) to call an event")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--segments", default=None, help="JSON file with [[start_frame,end_frame],...] to analyse (e.g. wide-shot ranges)")
    ap.add_argument("--net-px", default=None, help="pixel (x,y) of the top tape at the CENTRE of the net; enables 3D physics validation of bounces")
    ap.add_argument("--net-h", type=float, default=2.83, help="height of the net centre in ft (default 2.83 = 34 in)")
    ap.add_argument("--save-track", default=None, help="save the tracking result (pickle) so later runs can skip the slow video pass")
    ap.add_argument("--load-track", default=None, help="load a saved tracking result instead of reading the video again")
    ap.add_argument("--lenient", action="store_true", help="also count one-sided and far-half bounces (less reliable on broadcast footage)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    corners = parse_corners(args.corners)
    if args.load_track:
        import pickle
        meta, ball, boxes = pickle.load(open(args.load_track, "rb"))
    else:
        meta, ball, boxes = (pass1_color if args.ball_hsv else pass1)(args, corners)
        if args.save_track:
            import pickle
            pickle.dump((meta, ball, boxes), open(args.save_track, "wb"))
    sc = meta["scale"]
    H = cv2.getPerspectiveTransform(corners * sc, COURT_PTS)
    Hinv = np.linalg.inv(H)
    band, nh = net_band(Hinv)
    fps = meta["fps"]; _FPS[0] = fps

    Mh, cal = None, None
    if args.net_px and CAL is not None:
        nx, ny = [float(v) for v in args.net_px.split(",")]
        cal = CAL.calibrate(corners * sc, meta["W"], meta["H"], net_obs=[((10.0, 22.0, args.net_h), (nx, ny))])
        Mh = ARC.height_matrix(cal["M"])
        print(f"camera calibrated: focal {cal['f']:.0f}px, court fit {cal['e_court']:.2f}px, net fit {cal['e_net']:.1f}px, "
              f"camera {cal['cam'][2]:.0f} ft up and {cal['cam'][1] - 44:.0f} ft behind the near baseline", file=sys.stderr)

    rallies_raw = segments_from_ball(ball, fps)
    all_shots, rallies_out, events_all, unverified, unclear = [], [], [], [], 0
    for grp in rallies_raw:
        if Mh is not None:
            events = events_validated(grp, ball, boxes, H, Hinv, Mh, fps, min(args.min_dv, 2.0))
            tail = None
        else:
            events = []
            for seg in grp:
                events += detect_events(seg, fps, boxes, H, args.min_dv)
            events = fix_events(events, H)
            lf = grp[-1][-1]
            tail = (int(lf[0]), float(lf[1]), float(lf[2]), *to_court(H, float(lf[1]), float(lf[2])))
        if Mh is not None and not args.lenient:
            keep = []
            for e in events:
                if e["kind"] == "bounce" and not (e.get("sided") == 2 and 24.0 <= e["cy"] <= 47.5 and -3.5 <= e["cx"] <= 23.5):
                    unverified.append(make_shot(e)); continue
                keep.append(e)
            events = keep
        events_all += events
        last_px = tuple(grp[-1][-1, 1:3]) if len(grp) else None
        shots, ended = analyse_rally(events, last_px, band, nh, tail)
        if not shots or ended is None:
            continue
        all_shots += shots
        if ended["reason"].startswith("Unclear"):
            unclear += 1
            continue
        rallies_out.append(dict(n=len(rallies_out) + 1, t0=float(grp[0][0, 0] / fps), shots=len(shots), **ended))

    sig = {side: spread([s for s in all_shots if s["hitter"] == side]) for side in ("near", "far")}
    for s in all_shots:
        m = min(6.0, max(2.5, 1.5 * sig[s["hitter"]]))
        s["advice"], s["target"] = advise(s, m)
    all_shots.sort(key=lambda s: s["t"])
    stats = build_stats(all_shots, rallies_out)
    analysed = sum(b - a for a, b in meta["segments"]) / fps if meta.get("segments") else meta["nframes"] / fps
    note = ""
    if Mh is not None and not args.lenient:
        note = (f"Only bounces the physics check confirmed with the ball seen on both sides, on the near half of the court, are counted. "
                f"{len(unverified)} further contacts were not counted (far half of the court or ball not seen after contact) and "
                f"{unclear} rallies had no clear ending.")
        if len(all_shots) < 30:
            note += f" Only {len(all_shots)} bounces were counted, so treat the percentages as indicative, not precise."
    res = dict(meta=dict(video=os.path.basename(args.video), fps=fps, seconds=analysed, note=note, unverified=len(unverified), unclear_rallies=unclear),
               unverified=unverified,
               stats=stats, rallies=rallies_out, shots=all_shots,
               coaching={side: coaching_text(side, stats, all_shots) for side in ("near", "far")})
    with open(os.path.join(args.out, "report.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    with open(os.path.join(args.out, "report.html"), "w") as fh:
        fh.write(build_html(res))
    if not args.no_video:
        annotate(args, meta, ball, events_all, all_shots, H, Hinv, os.path.join(args.out, "annotated.mp4"))
    o = stats["overall"]
    print(f"shots tracked: {o['shots']}  in-bounds: {o['in_bounds']}  accuracy: {o['accuracy_pct']}%  rallies: {len(rallies_out)}")
    for r in rallies_out:
        print(f"  rally {r['n']} @ {r['t0']:.1f}s: {r['loser']}-side player lost - {r['reason']}")


if __name__ == "__main__":
    main()
