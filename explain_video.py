#!/usr/bin/env python3
"""
Turn analyse output into a short explainer video (summary, landings map, why each point was lost, coaching tips).

    python explain_video.py results/report.json --out results/explain.mp4

Also writes explain_script.txt (a narration script you can read out or feed to any text-to-speech tool).
Needs: pip install pillow opencv-python numpy   (ffmpeg optional, used to make the file play everywhere)
"""
import argparse, json, os, shutil, subprocess, sys, textwrap
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
COURT_W, COURT_L, NET_Y, KITCHEN = 20.0, 44.0, 22.0, 7.0
BG, PANEL, FG, MUT = (22, 24, 23), (34, 38, 36), (240, 240, 235), (155, 160, 155)
GOOD, OUT, CLOSE, MID, LINE, FLOOR = (64, 190, 112), (230, 80, 80), (232, 176, 40), (120, 140, 235), (120, 150, 125), (38, 58, 44)
SC = 11.2                       # px per foot
OX, OY = 70, 90                 # court origin (far-left corner) on screen


def font(size, bold=False):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
              "/usr/share/fonts/truetype/liberation/LiberationSans-%s.ttf" % ("Bold" if bold else "Regular"),
              "C:/Windows/Fonts/%s.ttf" % ("arialbd" if bold else "arial"), "/System/Library/Fonts/Helvetica.ttc"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F = {k: font(s, b) for k, (s, b) in dict(h1=(54, True), h2=(34, True), h3=(26, True), body=(24, False), small=(19, False), big=(88, True)).items()}


def better_option(r, last):
    rs = r["reason"].lower()
    if "net" in rs:
        return "Add lift: aim to clear the net by 1 to 2 ft and use a softer, higher-arc dink or drop instead of a flat shot."
    if "double bounce" in rs:
        return "Move earlier and meet the ball on the rise; if it is out of reach, a deeper recovery lob buys time."
    if "not returned" in rs:
        return "Hard to tell if this was a winner or a miss. Watch the clip: if it was a miss, split step earlier and cover the middle."
    return last["advice"] if last else ""


def team(s):
    return "Near-side player" if s == "near" else "Far-side player"


def wrap(draw, text, fnt, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width:
            cur = t
        else:
            lines.append(cur); cur = w
    return lines + ([cur] if cur else [])


def para(draw, xy, text, fnt, width, fill=FG, gap=8):
    x, y = xy
    for ln in wrap(draw, text, fnt, width):
        draw.text((x, y), ln, font=fnt, fill=fill)
        y += fnt.size + gap
    return y


def P(x, y):
    return OX + x * SC, OY + y * SC


def court(draw, shots=(), highlight=None, arrows=True, dim=False):
    x0, y0 = P(0, 0); x1, y1 = P(COURT_W, COURT_L)
    draw.rectangle([x0 - 40, y0 - 50, x1 + 40, y1 + 50], fill=PANEL)
    draw.rectangle([x0, y0, x1, y1], fill=FLOOR, outline=LINE, width=3)
    for yy in (NET_Y - KITCHEN, NET_Y + KITCHEN):
        draw.line([P(0, yy), P(COURT_W, yy)], fill=LINE, width=2)
    for a, b in ((0, NET_Y - KITCHEN), (NET_Y + KITCHEN, COURT_L)):
        draw.line([P(10, a), P(10, b)], fill=LINE, width=2)
    draw.line([P(-1.2, NET_Y), P(COURT_W + 1.2, NET_Y)], fill=FG, width=4)
    draw.text((x0 + 5, y0 - 38), "FAR SIDE", font=F["small"], fill=MUT)
    draw.text((x0 + 5, y1 + 14), "NEAR SIDE", font=F["small"], fill=MUT)
    for s in shots:
        col = OUT if not s["inside"] else (CLOSE if s.get("close") else (MID if s["zone"] == "mid" else GOOD))
        if dim:
            col = tuple(int(c * 0.45 + 30) for c in col)
        cx, cy = P(s["x"], s["y"])
        if arrows and s.get("target") and s is highlight:
            tx, ty = P(*s["target"])
            draw.line([(cx, cy), (tx, ty)], fill=FG, width=3)
            ang = np.arctan2(ty - cy, tx - cx)
            for da in (2.6, -2.6):
                draw.line([(tx, ty), (tx + 14 * np.cos(ang + da), ty + 14 * np.sin(ang + da))], fill=FG, width=3)
            draw.ellipse([tx - 9, ty - 9, tx + 9, ty + 9], outline=GOOD, width=3)
        r = 11 if s is highlight else 7
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=BG, width=2)


def legend(draw, x, y):
    for i, (c, t) in enumerate(((GOOD, "in, good placement"), (MID, "mid-court"), (CLOSE, "in, near the line"), (OUT, "out"))):
        draw.ellipse([x, y + i * 30 + 4, x + 14, y + i * 30 + 18], fill=c)
        draw.text((x + 26, y + i * 30), t, font=F["small"], fill=MUT)


def fade(img, k):
    return Image.blend(Image.new("RGB", (W, H), BG), img, max(0.0, min(1.0, k)))


def new():
    im = Image.new("RGB", (W, H), BG)
    return im, ImageDraw.Draw(im)


def scenes(rep):
    st, shots, rallies = rep["stats"], rep["shots"], rep["rallies"]
    script = []
    n = st["overall"]["shots"]; acc = st["overall"]["accuracy_pct"]

    # 1 title ------------------------------------------------------------
    def title(f, total):
        im, d = new()
        d.text((80, 110), "Match review", font=F["h1"], fill=FG)
        d.text((80, 185), f"{rep['meta']['seconds']:.0f} seconds analysed, {n} landings, {len(rallies)} rallies", font=F["body"], fill=MUT)
        d.text((80, 270), f"{acc:.0f}%" if acc is not None else "n/a", font=F["big"], fill=GOOD)
        d.text((80, 385), "of shots landed in bounds", font=F["h3"], fill=FG)
        for i, side in enumerate(("near", "far")):
            s = st[side]
            x = 80 + i * 400
            d.rounded_rectangle([x, 470, x + 360, 640], 16, fill=PANEL)
            d.text((x + 24, 486), team(side), font=F["h3"], fill=MUT)
            d.text((x + 24, 526), f"{s['accuracy_pct']:.0f}% in" if s["accuracy_pct"] is not None else "n/a", font=F["h2"], fill=FG)
            d.text((x + 24, 580), f"{s['in_bounds']}/{s['shots']} shots   |   {s['points_lost']} points lost", font=F["small"], fill=MUT)
        return fade(im, f / 10)
    script.append(("Match review", 3.5, f"Here is the match review. Out of {n} tracked shots, {acc:.0f} percent landed in bounds. "
                   f"The near team hit {st['near']['accuracy_pct']:.0f} percent and the far team {st['far']['accuracy_pct']:.0f} percent."
                   if acc is not None and st['near']['accuracy_pct'] is not None and st['far']['accuracy_pct'] is not None else "Here is the match review."))
    yield title, 3.5

    # 2 landings animation ---------------------------------------------------
    per = min(0.55, 11.0 / max(1, n))
    dur = max(3.0, n * per + 1.5)

    def land(f, total):
        t = f / FPS
        k = min(n, int(t / per) + 1)
        im, d = new()
        court(d, shots[:k], highlight=shots[k - 1] if k else None, arrows=False)
        legend(d, 420, 100)
        x = 420
        d.text((x, 260), "Where every shot landed", font=F["h2"], fill=FG)
        cur = shots[k - 1]
        nin = sum(s["inside"] for s in shots[:k])
        d.text((x, 320), f"{nin} of {k} in bounds so far", font=F["h3"], fill=GOOD)
        d.rounded_rectangle([x, 380, W - 60, 640], 16, fill=PANEL)
        d.text((x + 22, 396), f"{cur['t']:.1f}s   {team(cur['hitter'])} hit", font=F["h3"], fill=MUT)
        res = "OUT" if not cur["inside"] else cur["zone"].upper()
        d.text((x + 22, 436), res, font=F["h2"], fill=OUT if not cur["inside"] else FG)
        para(d, (x + 22, 490), cur["advice"], F["body"], W - 60 - x - 44, fill=FG)
        return fade(im, f / 8)
    if n:
        script.append(("Landings", dur, "This map shows where each shot landed. Green is in bounds with good placement, blue is mid-court, "
                       "yellow is close to the line and red is out."))
        yield land, dur

    # 3 rallies ----------------------------------------------------------------
    starts = [r["t0"] for r in rallies] + [1e9]
    for i, r in enumerate(rallies[:10]):
        rs = [s for s in shots if starts[i] - 0.05 <= s["t"] < starts[i + 1] - 0.05]
        last = rs[-1] if rs else None

        def card(f, total, r=r, rs=rs, last=last):
            im, d = new()
            court(d, rs, highlight=last, dim=False)
            x = 420
            d.text((x, 100), f"Point {r['n']}  -  {r['t0']:.0f}s into the clip", font=F["h3"], fill=MUT)
            d.text((x, 150), f"{team(r['loser'])} lost the point", font=F["h1"], fill=FG)
            d.rounded_rectangle([x, 240, W - 60, 330], 16, fill=PANEL)
            d.text((x + 24, 262), r["reason"], font=F["h2"], fill=OUT)
            y = para(d, (x, 360), r["detail"], F["body"], W - 60 - x, fill=MUT)
            bo = better_option(r, last)
            if bo:
                d.text((x, y + 24), "Better option at that moment", font=F["h3"], fill=GOOD)
                para(d, (x, y + 70), bo, F["body"], W - 60 - x, fill=FG)
            return fade(im, f / 8)
        say = f"Point {r['n']}. The {team(r['loser']).lower()} lost it. {r['reason']}. {r['detail']}"
        if better_option(r, last):
            say += f" A better option: {better_option(r, last)}"
        script.append((f"Point {r['n']}", 5.0, say))
        yield card, 5.0

    # 4 coaching -------------------------------------------------------------------
    for side in ("near", "far"):
        txt = rep["coaching"][side]

        def tips(f, total, side=side, txt=txt):
            im, d = new()
            s = st[side]
            d.text((80, 90), f"{team(side)}: what to work on", font=F["h1"], fill=FG)
            z = s["zones"]
            d.rounded_rectangle([80, 190, W - 80, 330], 16, fill=PANEL)
            labels = [("Kitchen", z["kitchen"], GOOD), ("Deep", z["deep"], GOOD), ("Mid-court", z["mid"], MID), ("Out", z["out"], OUT)]
            for j, (lb, v, c) in enumerate(labels):
                xx = 120 + j * 270
                d.text((xx, 210), str(v), font=F["big"], fill=c)
                d.text((xx, 305 - 10), lb, font=F["small"], fill=MUT)
            para(d, (80, 370), txt, F["h3"], W - 160, fill=FG, gap=12)
            if s["loss_reasons"]:
                d.text((80, 560), "Points lost: " + ", ".join(f"{k} x{v}" for k, v in s["loss_reasons"].items()), font=F["body"], fill=MUT)
            return fade(im, f / 8)
        script.append((f"{team(side)} tips", 6.0, f"{team(side)}. {txt}"))
        yield tips, 6.0

    # 5 end --------------------------------------------------------------------------
    def end(f, total):
        im, d = new()
        d.text((80, 260), "Keep the ball in play,", font=F["h1"], fill=FG)
        d.text((80, 335), "aim for deep corners and the kitchen.", font=F["h1"], fill=GOOD)
        d.text((80, 450), "Automated estimate from one camera: calls within about 1 ft of a line are uncertain.", font=F["small"], fill=MUT)
        return fade(im, f / 8)
    script.append(("End", 3.0, "Keep the ball in play, and aim for the deep corners and the kitchen."))
    yield end, 3.0
    yield script, 0  # sentinel with narration data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report")
    ap.add_argument("--out", default="explain.mp4")
    a = ap.parse_args()
    rep = json.load(open(a.report))
    if not rep["shots"]:
        sys.exit("no shots in report - nothing to explain")
    items = list(scenes(rep))
    script = items[-1][0]; items = items[:-1]
    tmp = a.out + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    total = 0
    for fn, dur in items:
        nf = int(dur * FPS)
        for f in range(nf):
            vw.write(cv2.cvtColor(np.array(fn(f, nf)), cv2.COLOR_RGB2BGR))
        total += dur
    vw.release()
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", a.out])
        if r.returncode == 0:
            os.remove(tmp)
        else:
            os.replace(tmp, a.out)
    else:
        os.replace(tmp, a.out)
    with open(os.path.splitext(a.out)[0] + "_script.txt", "w") as fh:
        t = 0.0
        for (title, dur, say), (_, d2) in zip(script, items):
            fh.write(f"[{t:5.1f}s] {title}\n{say}\n\n"); t += dur
    print(f"wrote {a.out} ({total:.0f}s) and narration script")


if __name__ == "__main__":
    main()
