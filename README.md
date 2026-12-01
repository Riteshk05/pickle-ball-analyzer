# Pickleball Shot Accuracy Analyser  (v2, tuned on the Ben Johns v Hunter Johnson broadcast)

pip install opencv-python numpy scipy pillow

## Pipeline for a TV broadcast (wide court camera + cutaways)
1. pick_corners.py game.mp4              click the 4 court corners   -> --corners
2. pick_corners.py game.mp4 --net        click the top tape at the centre of the net -> --net-px
3. pick_corners.py game.mp4 --color      click the ball on a few frames  -> --ball-hsv
4. find_wide_shots.py game.mp4 --corners "..." --ref-time 120 --out segments.json
        finds the stretches where the whole court is on screen (skips close-ups, replays, interviews)
5. analyze.py game.mp4 --corners "..." --ball-hsv "..." --ball-px 9 --net-px "x,y" --segments segments.json \
        --out results --no-video --save-track results/track.pkl
        (the slow video pass is cached; re-run quickly with --load-track results/track.pkl)
6. evidence.py results/report.json game.mp4 --out results/review.html
        a strip of video frames for every bounce so you can CHECK each call by eye
7. explain_video.py results/report.json --out results/explain.mp4   (needs enough bounces to be meaningful)

run_ben_johns.sh has the exact settings for the supplied match.

## What changed from v1 (after studying the real video)
- Colour-first ball tracker with a court region of interest and static-clutter suppression (broadcast ball is ~9 px).
- Camera calibration from the court lines + net height (calib.py), so the code knows 3D geometry.
- Bounce validation (arcs.py): a candidate bounce must fit a ballistic arc that touches the ground at that spot,
  fall in and rebound, and must not reverse direction or sit at a player's racket. This removed ~60% of false
  bounces that plain image-motion kinks produced (paddle hits, blurred ball, net).
- Only bounces confirmed with the ball seen on BOTH sides and on the NEAR half of the court are counted.
  Everything else is listed separately for review, not folded into the percentage.

## Honest limits
- Far half of the court: the camera is behind the near baseline, so far-end depth is compressed ~4x. Landing calls
  there (and next to the far player) were not reliable, so they are not counted.
- The ball is lost around players, the net and white line glare; many bounces are never seen on both sides.
  On the supplied match only ~11 bounces in ~13 minutes of wide-shot play met the standard. Percentages from
  such a small sample are indicative only.
- "Why a point was lost" is only given when the ending is visible (out / net / double bounce); otherwise
  it is counted as an unclear ending and not blamed on either player.
- A trained ball detector (e.g. TrackNet-style, needs a GPU and training data) would find far more bounces; that
  is the next step if you want match-level statistics.
