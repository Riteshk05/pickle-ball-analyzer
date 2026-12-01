"""Compare analyser output with the synthetic ground truth (demo_truth.json)."""
import json, subprocess, sys, math, numpy as np
tr = json.load(open("demo_truth.json"))
cmd = ["python3", "analyze.py", "demo.mp4", "--corners", tr["corners"], "--ball-hsv", "20,120,150,40,255,255",
       "--ball-px", "7.5", "--out", "results", "--no-video"] + sys.argv[1:]
print(subprocess.run(cmd, capture_output=True, text=True).stdout)
rep = json.load(open("results/report.json"))
truth = []
for ri, r in enumerate(tr["rallies"]):
    for k in range(r["b0"], r["final"] + 1):
        b = tr["bounces"][k]; truth.append(dict(t=b["t"], x=b["x"], y=b["y"], rally=ri + 1))
inside = lambda x, y: 0 <= x <= 20 and 0 <= y <= 44
used = set(); errs = []; agree = 0; matched = 0
for b in truth:
    c = [(abs(s["t"] - b["t"]), i) for i, s in enumerate(rep["shots"]) if i not in used]
    if c and min(c)[0] < 0.15:
        i = min(c)[1]; used.add(i); matched += 1; s = rep["shots"][i]
        errs.append(math.hypot(s["x"] - b["x"], s["y"] - b["y"])); agree += (s["inside"] == inside(b["x"], b["y"]))
print(f"true landings: {len(truth)}  detected & matched: {matched}  extra detections: {len(rep['shots']) - len(used)}")
if errs: print(f"landing error (ft): median {np.median(errs):.2f}, p90 {np.percentile(errs, 90):.2f};  in/out agreement {agree}/{matched}")
true_in = sum(inside(b['x'], b['y']) for b in truth)
print(f"true in-bounds accuracy {100*true_in/len(truth):.0f}%   analyser {rep['stats']['overall']['accuracy_pct']}%")
exp = [("far", "Hit long"), ("near", "net"), ("near", "Hit wide"), ("far", "Double"), ("far", "Hit long"), ("far", "Double|Not returned")]
import re
ok = 0
for e, r in zip(exp, rep["rallies"]):
    good = (r["loser"] == e[0]) and re.search(e[1], r["reason"]) is not None; ok += good
    print(f"  rally {r['n']}: expected {e[0]} / {e[1]:<18} got {r['loser']} / {r['reason']:<40} {'OK' if good else 'MISS'}")
print(f"rally outcomes correct: {ok}/{len(exp)} (analyser found {len(rep['rallies'])} rallies)")
