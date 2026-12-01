"""
Ground-contact validation from one calibrated camera.

A candidate bounce (a kink in the 2D ball track) is accepted only if a *joint ballistic model* explains the nearby
observations: the ball is exactly at height 0 at the contact point G, falls in with velocity Vb before and leaves with
velocity Va after. With the camera matrix known, the model is linear in (G, Vb, Va), so it is solved by least squares.
A paddle hit or tracking jitter happens in the air, where this pinned model leaves a large pixel residual.
"""
import math
import numpy as np

G = 32.174  # ft/s^2


def height_matrix(M):
    """Camera matrix acting on (x, y, height_ft, 1); the calibrated court frame has Z pointing into the ground."""
    Mh = np.array(M, float).copy(); Mh[:, 2] *= -1.0
    return Mh


def project_h(Mh, P):
    X = np.hstack([P, np.ones((len(P), 1))]) @ Mh.T
    return X[:, :2] / X[:, 2:3]


def _solve(Mh, ts, uv, iters=2):
    """Unknowns th=[gx,gy, vbx,vby,vbh, vax,vay,vah]; ts = seconds relative to contact."""
    n = len(ts); w = np.ones(n); th = None
    for _ in range(iters + 1):
        A = np.zeros((2 * n, 8)); b = np.zeros(2 * n)
        for k in range(2):
            r = Mh[k][None, :] - (uv[:, k:k + 1]) * Mh[2][None, :]
            before = ts <= 0
            col = np.where(before, 2, 5)
            row = np.arange(n) * 2 + k
            A[row, 0] = r[:, 0]; A[row, 1] = r[:, 1]
            for j in range(3):
                A[row[before], 2 + j] = (r[:, j] * ts)[before]
                A[row[~before], 5 + j] = (r[:, j] * ts)[~before]
            b[row] = -(r[:, 3] + r[:, 2] * (-0.5 * G * ts * ts))
        ww = np.repeat(w, 2)
        th, *_ = np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)
        P = _pos(th, ts)
        depth = Mh[2, 0] * P[:, 0] + Mh[2, 1] * P[:, 1] + Mh[2, 2] * P[:, 2] + Mh[2, 3]
        w = np.median(np.abs(depth)) / np.maximum(np.abs(depth), 1e-3)
    res = np.linalg.norm(project_h(Mh, P) - uv, axis=1)
    return th, res


def _pos(th, ts):
    v = np.where((ts <= 0)[:, None], th[None, 2:5], th[None, 5:8])
    return np.stack([th[0] + v[:, 0] * ts, th[1] + v[:, 1] * ts, v[:, 2] * ts - 0.5 * G * ts * ts], axis=1)


def validate_bounce(ball, Mh, f_c, fps, win=9, max_rms=3.0, need_each_side=4, one_sided_min=6):
    """Return dict(ok, rms, cx, cy, t, vb, va, sided, reason) for a candidate ground contact near frame f_c."""
    fr = [f for f in range(int(f_c) - win, int(f_c) + win + 1) if f in ball]
    best = None
    for d in np.arange(-1.5, 1.51, 0.25):
        tc = (f_c + d) / fps
        ts = np.array([f / fps - tc for f in fr]); uv = np.array([ball[f] for f in fr], float)
        nb = int((ts <= 0).sum()); na = int((ts > 0).sum())
        if nb >= need_each_side and na >= need_each_side:
            sided = 2
        elif nb >= one_sided_min and na <= 1:
            sided = 1                      # track ends at the contact (ball hidden or lost afterwards)
            keep = ts <= 0.012
            ts, uv = ts[keep], uv[keep]
        else:
            continue
        th, res = _solve(Mh, ts, uv)
        rms = float(np.sqrt(np.mean(res ** 2)))
        if best is None or rms < best["rms"]:
            best = dict(rms=rms, th=th, tc=tc, sided=sided)
    if best is None:
        return dict(ok=False, reason="not enough track around the contact", rms=None)
    th = best["th"]; vb, va = th[2:5], th[5:8]
    out = dict(rms=best["rms"], cx=float(th[0]), cy=float(th[1]), t=float(best["tc"]), vb=vb.tolist(), va=va.tolist(),
               sided=best["sided"])
    hsb = math.hypot(vb[0], vb[1]); hsa = math.hypot(va[0], va[1])
    why = []
    if best["rms"] > max_rms: why.append("pixel residual %.1f > %.1f" % (best["rms"], max_rms))
    if not (-35.0 <= vb[2] <= -3.0): why.append("vertical speed before contact %.0f ft/s not a plausible fall" % vb[2])
    if hsb > 130: why.append("implausible speed")
    if best["sided"] == 2:
        if va[2] - vb[2] < 4: why.append("no upward rebound (%.0f -> %.0f ft/s)" % (vb[2], va[2]))
        if va[2] > 40: why.append("rebound too fast")
        if hsb > 3 and hsa > 1.2 * hsb + 2: why.append("speeds up horizontally")
        if vb[2] < -1 and not (0.2 <= va[2] / -vb[2] <= 1.15): why.append("implausible rebound ratio")
        if vb[1] * va[1] < -2.0: why.append("ball reverses direction up/down the court (paddle hit, not a bounce)")
    else:
        if not (-1.5 <= th[0] <= 21.5 and -1.5 <= th[1] <= 45.5): why.append("one-sided contact outside the court")
    if not (-3.5 <= th[0] <= 23.5 and -3.5 <= th[1] <= 47.5): why.append("more than 3.5 ft outside the lines: not reliable")
    out["ok"] = not why; out["reason"] = "; ".join(why)
    return out
