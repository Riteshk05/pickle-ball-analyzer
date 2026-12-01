#!/usr/bin/env python3
"""
Build review.html: for every bounce the analyser called, a strip of the 9 video frames around it, with the fitted
ground-contact point marked. Out calls and close calls come first, so you can check them by eye.

    python evidence.py results/report.json game.mp4 --out results/review.html
"""
import argparse, base64, html, json, sys
import cv2
import numpy as np


def strip(cap, s, half=4, tile=150, crop=56):
    x, y = int(round(s["px"])), int(round(s["py"]))
    tiles = []
    for d in range(-half, half + 1):
        f = s["frame"] + d
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            tiles.append(np.zeros((tile, tile, 3), np.uint8)); continue
        H, W = im.shape[:2]
        x0 = min(max(x - crop, 0), W - 2 * crop); y0 = min(max(y - crop, 0), H - 2 * crop)
        t = cv2.resize(im[y0:y0 + 2 * crop, x0:x0 + 2 * crop], (tile, tile), interpolation=cv2.INTER_CUBIC)
        if d == 0:
            cx, cy = int((x - x0) * tile / (2 * crop)), int((y - y0) * tile / (2 * crop))
            cv2.drawMarker(t, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
            cv2.rectangle(t, (0, 0), (tile - 1, tile - 1), (0, 0, 255), 2)
        cv2.putText(t, f"{d:+d}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    img = np.hstack(tiles)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return base64.b64encode(buf.tobytes()).decode()


CSS = """:root{--bg:#fafaf7;--fg:#1c1c1a;--mut:#6b6b66;--card:#fff;--bd:#e3e3dc;--out:#d64545;--warn:#c98a10;--ok:#2f9e5b}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ececE6;--mut:#9a9a92;--card:#1f1f1c;--bd:#33332f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}
.sub{color:var(--mut);margin:0 0 16px}.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:12px 14px;margin:10px 0}
.row{display:flex;gap:14px;align-items:baseline;flex-wrap:wrap;margin-bottom:8px}.tag{padding:1px 9px;border-radius:99px;font-size:12px;border:1px solid var(--bd)}
.out{color:var(--out);border-color:var(--out)}.close{color:var(--warn);border-color:var(--warn)}.in{color:var(--ok);border-color:var(--ok)}
.mut{color:var(--mut);font-size:13px}img{max-width:100%;height:auto;display:block;border-radius:8px;border:1px solid var(--bd)}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report"); ap.add_argument("video"); ap.add_argument("--out", default="review.html")
    a = ap.parse_args()
    rep = json.load(open(a.report)); shots = rep["shots"]
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit("cannot open video")

    def rank(s):
        return (0 if not s["inside"] else (1 if s["margin"] < 0.8 else 2), s["t"])
    order = sorted(shots, key=rank)
    h = [f"<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Bounce review</title><style>{CSS}</style><main><h1>Bounce review</h1>"
         f"<p class='sub'>{len(shots)} counted bounces, {len(rep.get('unverified', []))} not counted. Each strip shows the frames around the bounce (-4 to +4); the red cross marks where the analyser "
         f"says the ball touched the court. Check that the ball really meets the ground at the cross, and where the nearest line is.</p>"]
    unv = rep.get("unverified", [])
    groups = [("Called OUT", lambda s: not s["inside"]), ("Close to a line (in by less than 0.8 ft)", lambda s: s["inside"] and s["margin"] < 0.8),
              ("Clearly in", lambda s: s["inside"] and s["margin"] >= 0.8)]
    groups.append(("NOT COUNTED: contacts the physics check could not confirm (far half of the court, or ball not seen after contact). "
                   "Many of these are paddle hits or the ball in mid-air; shown so you can judge", lambda s: True))
    for gi, (title, test) in enumerate(groups):
        sel = [s for s in order if test(s)] if gi < 3 else sorted(unv, key=lambda s: s["t"])
        if not sel:
            continue
        h.append(f"<h2>{title} ({len(sel)})</h2>")
        for s in sel:
            b64 = strip(cap, s)
            cls = "out" if not s["inside"] else ("close" if s["margin"] < 0.8 else "in")
            res = "OUT" if not s["inside"] else "IN"
            side = "near" if s["hitter"] == "near" else "far"
            h.append(f"<div class='card'><div class='row'><b>{s['t']:.1f}s</b><span class='tag {cls}'>{res}</span>"
                     f"<span class='mut'>landed at ({s['x']:.1f}, {s['y']:.1f}) ft, {abs(s['margin']):.1f} ft {'outside' if not s['inside'] else 'inside'} the nearest line</span>"
                     f"<span class='mut'>hit from the {side} side</span>"
                     f"<span class='mut'>fit {(s.get('rms') or 0):.1f}px{', ball not seen after contact' if s.get('sided') == 1 else ''}</span></div>"
                     f"<img alt='frames around the bounce at {s['t']:.1f}s' src='data:image/jpeg;base64,{b64}'></div>")
    h.append("</main></html>")
    open(a.out, "w").write("".join(h))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
