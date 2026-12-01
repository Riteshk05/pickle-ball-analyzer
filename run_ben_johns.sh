#!/bin/sh
# Settings found for: vidssave.com Ben Johns v Hunter Johnson at the Carvana Mesa Cup 720P.mp4
V="vidssave.com Ben Johns v Hunter Johnson at the Carvana Mesa Cup 720P.mp4"
CORNERS="474.7,242.2,866.5,237.4,1084.1,609.1,249.7,611.7"
python find_wide_shots.py "$V" --corners "$CORNERS" --ref-time 120 --out segments.json
python analyze.py "$V" --corners "$CORNERS" --ball-hsv "22,90,130,48,255,255" --ball-px 9 --net-px "673,290" \
       --segments segments.json --out results --no-video --save-track results/track.pkl --verbose
python evidence.py results/report.json "$V" --out results/review.html
