#!/usr/bin/env python3
"""Render a synthetic pickleball match (perspective camera, physics ball, moving players) + ground truth."""
import json, math, sys
import cv2
import numpy as np

W, H, FPS = 1280, 720, 30
G, E, DT = 32.2, 0.74, 1 / 240
FX = 900.0
CAM = np.array([10.0, 66.0, 18.0]); TGT = np.array([10.0, 31.0, 0.0])
f_ = (TGT - CAM) / np.linalg.norm(TGT - CAM)
right = np.cross(f_, [0, 0, 1]); right /= np.linalg.norm(right)
down = np.cross(f_, right)
R = np.vstack([right, down, f_]); rvec, _ = cv2.Rodrigues(R); tvec = (-R @ CAM).reshape(3, 1)
K = np.array([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]], float)


def proj(pts):
    """court coords (x,y,z) -> pixels. world X = 20 - x so image-right == +x."""
    p = np.array(pts, float).reshape(-1, 3).copy(); p[:, 0] = 20 - p[:, 0]
    out, _ = cv2.projectPoints(p, rvec, tvec, K, None)
    return out.reshape(-1, 2)


class Ball:
    def __init__(s, x, y, z, vx, vy, vz):
        s.x, s.y, s.z, s.vx, s.vy, s.vz = x, y, z, vx, vy, vz; s.dead = False; s.netlive = False


log, bounces, hits_kf = [], [], []   # log rows: (t,x,y,z)


def step(b, t):
    py = b.y
    b.vz -= G * DT
    b.x += b.vx * DT; b.y += b.vy * DT; b.z += b.vz * DT
    if b.netlive and not b.dead and (py - 22) * (b.y - 22) < 0 and b.z < 3.0:
        b.vx = b.vy = 0.0; b.dead = True
    if b.z <= 0 and b.vz < 0:
        b.z = 0.0
        if abs(b.vz) > 3.0:
            bounces.append(dict(t=t, x=b.x, y=b.y, vz=-b.vz))
        b.vz = -E * b.vz; b.vx *= 0.93; b.vy *= 0.93
        if abs(b.vz) < 2.5:
            b.vz = 0.0


def launch(b, tx, ty, T, net=False):
    if net:
        dy = 22 - b.y; b.vy = dy / T; b.vx = (10 - b.x) / T * 0.5 + 0.0
        b.vz = (1.8 - b.z + 0.5 * G * T * T) / T
    else:
        b.vx = (tx - b.x) / T; b.vy = (ty - b.y) / T; b.vz = (0.5 * G * T * T - b.z) / T
    b.dead = False; b.netlive = bool(net)


def run(t0, script, serve_from):
    """script: list of dict(hitter, target, T, kind). Returns end time and rally result truth."""
    t = t0
    sx, sy = serve_from
    b = Ball(sx, sy, 2.4, 0, 0, 0)
    hits_kf.append((t, script[0]["hitter"], b.x, b.y))
    for k, sh in enumerate(script):
        if k > 0:
            b.z = max(b.z, 2.2)
            hits_kf.append((t, sh["hitter"], b.x, b.y))
        launch(b, *sh["target"], sh["T"], net=(sh.get("kind") == "net"))
        nb = len(bounces)
        while len(bounces) == nb and t < t0 + 60:
            log.append((t, b.x, b.y, b.z)); step(b, t); t += DT
        last = (k == len(script) - 1)
        if last or sh.get("kind") == "net":
            end = t + 1.1
            while t < end:
                log.append((t, b.x, b.y, b.z)); step(b, t); t += DT
            return t, nb
        end = t + 0.30
        while t < end:
            log.append((t, b.x, b.y, b.z)); step(b, t); t += DT
    return t, 0


def S(h, tx, ty, T=0.95, kind=None):
    return dict(hitter=h, target=(tx, ty), T=T, kind=kind)


rallies = [
    # near serves; ends: far hits long
    ([S("near", 14, 7), S("far", 6, 38), S("near", 14, 8), S("far", 8, 46.5, 0.9)], (15, 44.5)),
    # near hits into net
    ([S("near", 6, 9), S("far", 12, 34, 0.9), S("near", 10, 10, 0.9, "net")], (5, 44.5)),
    # near hits wide
    ([S("far", 13, 36, 0.95), S("near", 5, 10, 0.9), S("far", 14, 30, 0.8), S("near", -1.8, 15, 0.8)], (15, -0.5)),
    # far fails to return (double bounce)
    ([S("far", 5, 37), S("near", 12, 9, 0.9), S("far", 8, 36, 0.9), S("near", 14, 8, 0.9)], (5, -0.5)),
    # dinks, then near dinks long past the line
    ([S("near", 14, 7), S("far", 6, 37), S("near", 7, 17.5, 0.75), S("far", 13, 27.5, 0.7), S("near", 10, 18, 0.7), S("far", 10, 20.2 + 8.5, 0.8), S("near", 9, 6.5, 0.9), S("far", 10, 45.8, 0.9)], (15, 44.5)),
    # mid-court ball then winner not returned
    ([S("far", 12, 37), S("near", 8, 12, 0.85), S("far", 14, 36, 0.9), S("near", 6, 4, 0.9)], (6, -0.5)),
]

t = 1.5
truth_r = []
for script, srv in rallies:
    n0 = len(bounces)
    t_end, nbf = run(t, script, srv)
    truth_r.append(dict(t0=t, b0=n0, b1=len(bounces), final=nbf))
    t = t_end + 2.4
total = t + 0.5
log = np.array(log); nfr = int(total * FPS)

# player keyframes
neutral = {"near_a": (5, 40), "near_b": (15, 40), "far_a": (5, 4), "far_b": (15, 4)}
kf = {k: [(0.0, *v)] for k, v in neutral.items()}
for (th, side, hx, hy) in sorted(hits_kf):
    cand = [f"{side}_a", f"{side}_b"]
    nm = min(cand, key=lambda c: abs(neutral[c][0] - hx))
    off = 1.4 if side == "near" else -1.4
    kf[nm] += [(th - 0.6, *kf[nm][-1][1:]), (th, hx - 0.9, hy + off * 0.0), (th + 0.9, *neutral[nm])]
for k in kf:
    kf[k].sort()


def ppos(name, tt):
    a = np.array(kf[name]); jitter = 0.35 * math.sin(tt * 2.1 + hash(name) % 7)
    return float(np.interp(tt, a[:, 0], a[:, 1])) + jitter, float(np.interp(tt, a[:, 0], a[:, 2])) + 0.2 * math.cos(tt * 1.7)


# static background
bg = np.full((H, W, 3), (92, 112, 98), np.uint8)
cv2.rectangle(bg, (0, 0), (W, H // 5), (130, 150, 140), -1)
corners_c = [(0, 0, 0), (20, 0, 0), (20, 44, 0), (0, 44, 0)]
cp = proj(corners_c)
cv2.fillPoly(bg, [cp.astype(np.int32)], (150, 100, 55))
big = proj([(-6, -8, 0), (26, -8, 0), (26, 52, 0), (-6, 52, 0)])
for (x0, y0, x1, y1) in [(0, 0, 20, 0), (20, 0, 20, 44), (20, 44, 0, 44), (0, 44, 0, 0), (0, 15, 20, 15), (0, 29, 20, 29), (10, 0, 10, 15), (10, 29, 10, 44)]:
    p = proj([(x0, y0, 0), (x1, y1, 0)]).astype(int)
    cv2.line(bg, tuple(p[0]), tuple(p[1]), (240, 240, 240), 2)
net = proj([(-1, 22, 0), (21, 22, 0), (21, 22, 3), (-1, 22, 3)]).astype(np.int32)
cv2.fillPoly(bg, [net], (70, 70, 70)); cv2.polylines(bg, [net], True, (230, 230, 230), 2)
colors = {"near_a": (60, 60, 200), "near_b": (200, 120, 40), "far_a": (50, 170, 60), "far_b": (170, 60, 150)}

vw = cv2.VideoWriter("demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
rng = np.random.default_rng(1)
prev = None
truth_px = []
for i in range(nfr):
    tt = i / FPS
    fr = bg.copy()
    for nm in kf:
        x, y = ppos(nm, tt)
        foot, head = proj([(x, y, 0), (x, y, 5.6)]); wl, wr = proj([(x - 0.8, y, 0), (x + 0.8, y, 0)])
        wpx = abs(wr[0] - wl[0])
        cv2.rectangle(fr, (int(foot[0] - wpx / 2), int(head[1])), (int(foot[0] + wpx / 2), int(foot[1])), colors[nm], -1)
        cv2.circle(fr, (int(head[0]), int(head[1] - wpx * 0.2)), int(wpx * 0.28), (170, 200, 230), -1)
    j = np.searchsorted(log[:, 0], tt)
    vis = j < len(log) and abs(log[min(j, len(log) - 1), 0] - tt) < 0.01
    if vis:
        _, x, y, z = log[j]
        p = proj([(x, y, z)])[0]
        d = np.linalg.norm(np.array([x, y, z]) - np.array([20 - 10, 66, 18]))
        rad = max(3, int(0.122 * FX / d))
        if prev is not None:
            v = p - prev
            if np.hypot(*v) < 120:
                q = p - v * 0.12
                cv2.line(fr, tuple(np.int32(q)), tuple(np.int32(p)), (0, 230, 255), 2 * rad)
        cv2.circle(fr, tuple(np.int32(p)), rad, (0, 230, 255), -1)
        prev = p
        truth_px.append((i, float(p[0]), float(p[1]), float(z)))
    else:
        prev = None
    fr = np.clip(fr.astype(np.int16) + rng.normal(0, 2.0, fr.shape).astype(np.int16), 0, 255).astype(np.uint8)
    vw.write(fr)
vw.release()

corners_px = proj([(0, 0, 0), (20, 0, 0), (20, 44, 0), (0, 44, 0)])
truth = dict(corners=",".join(f"{v:.1f}" for v in corners_px.flatten()), fps=FPS,
             bounces=[dict(b, inside=bool(-0.0 <= b["x"] <= 20 and 0 <= b["y"] <= 44)) for b in bounces],
             rallies=truth_r, duration=total)
truth['ball_px'] = truth_px
json.dump(truth, open("demo_truth.json", "w"), indent=1)
print("corners:", truth["corners"]); print("frames", nfr, "duration", round(total, 1), "bounces", len(bounces))
