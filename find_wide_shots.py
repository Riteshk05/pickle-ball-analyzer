#!/usr/bin/env python3
"""
Broadcast videos cut between the wide court shot, close-ups, replays and interviews. The analyser only works on the
wide shot where the whole court is visible. This script finds those stretches and writes them to a JSON file.

    python find_wide_shots.py game.mp4 --corners "x1,y1,...,x8,y8" --ref-time 120 --out segments.json

--ref-time is any moment (seconds) when the wide shot is on screen; the court colour is learned from it.
Then:  python analyze.py game.mp4 ... --segments segments.json
"""
import argparse, json, sys
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--corners", required=True)
ap.add_argument("--ref-time", type=float, required=True); ap.add_argument("--out", default="segments.json")
ap.add_argument("--min-seconds", type=float, default=4.0); ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--step", type=int, default=15, help="look at every Nth frame")
a = ap.parse_args()

C = np.float32([float(v) for v in a.corners.split(",")]).reshape(4, 2)
cen = C.mean(0); inner = np.int32(cen + (C - cen) * 0.88)
cap = cv2.VideoCapture(a.video)
if not cap.isOpened(): sys.exit("cannot open video")
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
mask = np.zeros((H, W), np.uint8); cv2.fillPoly(mask, [inner], 255)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.ref_time * fps)); ok, ref = cap.read()
if not ok: sys.exit("cannot read the reference frame")
hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV); px = hsv[mask > 0]
med = np.median(px, axis=0); sd = np.maximum(px.std(0), [6, 25, 25])
lo = np.clip(med - [14, 2.2 * sd[1], 2.2 * sd[2]], 0, 255).astype(np.uint8); hi = np.clip(med + [14, 2.2 * sd[1], 2.2 * sd[2]], 0, 255).astype(np.uint8)
print("court colour (HSV) median", med.round(), file=sys.stderr)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
fr = []; f = 0
while True:
    if not cap.grab(): break
    if f % a.step == 0:
        ok, im = cap.retrieve()
        m = cv2.inRange(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), lo, hi)
        fr.append((f, float((m[mask > 0] > 0).mean())))
    f += 1
segs, s, prev = [], None, None
for f, v in fr:
    if v > a.threshold and s is None: s = f
    if v <= a.threshold and s is not None: segs.append([s, prev]); s = None
    prev = f
if s is not None: segs.append([s, prev])
segs = [x for x in segs if (x[1] - x[0]) / fps >= a.min_seconds]
json.dump(segs, open(a.out, "w"))
print(f"{len(segs)} wide-shot stretches, {sum(b - a_ for a_, b in segs) / fps:.0f} s of {f / fps:.0f} s -> {a.out}")
