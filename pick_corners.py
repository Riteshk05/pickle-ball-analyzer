#!/usr/bin/env python3
"""
Helper to run on YOUR computer (needs a display).

  python pick_corners.py game.mp4            -> click the 4 court corners; prints the --corners string
        order: far-left, far-right, near-right, near-left (outer edge of the lines)
  python pick_corners.py game.mp4 --color    -> click the ball (several frames: press SPACE to step ahead);
        prints a --ball-hsv range
  python pick_corners.py game.mp4 --net      -> click the TOP TAPE at the CENTRE of the net; prints --net-px
        (lets the analyser work out the camera and tell real bounces from paddle hits)
"""
import sys, cv2, numpy as np

path = sys.argv[1]; color = "--color" in sys.argv; net = "--net" in sys.argv
cap = cv2.VideoCapture(path); ok, frame = cap.read()
if not ok: sys.exit("cannot read video")
pts, samples = [], []
disp = frame.copy()

def redraw():
    global disp
    disp = frame.copy()
    for i, p in enumerate(pts):
        cv2.circle(disp, p, 6, (0, 255, 0), -1); cv2.putText(disp, str(i + 1), (p[0] + 8, p[1] - 8), 0, 0.8, (0, 255, 0), 2)
    for p in samples: cv2.circle(disp, p, 8, (0, 200, 255), 2)

def click(ev, x, y, *_):
    if ev != cv2.EVENT_LBUTTONDOWN: return
    if net:
        print('\n--net-px "%d,%d"\n' % (x, y)); pts[:] = [(x, y)]
    elif color:
        samples.append((x, y))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        vals = np.array([hsv[max(0, y - 2):y + 3, max(0, x - 2):x + 3].reshape(-1, 3).mean(0) for _ in [0]])
        print("HSV at click:", vals[0].round())
    elif len(pts) < 4:
        pts.append((x, y))
        if len(pts) == 4:
            print('\n--corners "%s"\n' % ",".join(f"{a},{b}" for a, b in pts))
    redraw()

cv2.namedWindow("pick"); cv2.setMouseCallback("pick", click)
print("click the top tape at the centre of the net; q to quit" if net else "click the corners (far-left, far-right, near-right, near-left); q to quit" if not color else
      "click the ball; SPACE = next frame (20 ahead); ENTER = print range; q = quit")
while True:
    cv2.imshow("pick", disp if len(disp) else frame)
    k = cv2.waitKey(30) & 0xFF
    if k == ord("q"): break
    if color and k == 32:
        for _ in range(20): ok, fr = cap.read()
        if ok: frame = fr; redraw()
    if color and k == 13 and samples:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        v = np.array([hsv[y - 2:y + 3, x - 2:x + 3].reshape(-1, 3).mean(0) for x, y in samples])
        lo = np.clip(v.min(0) - [10, 60, 60], 0, 255).astype(int); hi = np.clip(v.max(0) + [10, 60, 60], 0, 255)
        hi[0] = min(hi[0], 179)
        print('\n--ball-hsv "%s"\n' % ",".join(map(str, list(lo) + list(hi.astype(int)))))
cv2.destroyAllWindows()
