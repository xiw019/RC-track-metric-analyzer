"""Score single-car tracks against lab.autolabel detections.

precision  of the labelled frames the tracker calls observed, how many are on the car
recall     of all labelled frames, how many are observed and on the car
Also split by apparent size; far = smallest third of the labels.

    python -m lab.score_labels runs/labels.json runs/a/tracks.json ...
"""
import json, math, sys
import numpy as np

labels = json.load(open(sys.argv[1]))["labels"]
size = np.array([max(l["bbox"][2:]) for l in labels]); far = size <= np.quantile(size, 1 / 3)
print(f"{len(labels)} labels, body length {size.min():.0f}-{size.max():.0f} px, far <= {np.quantile(size, 1/3):.0f} px")
print(f"{'run':34s}{'ms':>7s}{'claimed':>9s}{'precision':>10s}{'recall':>8s}{'far rec.':>9s}")
for path in sys.argv[2:]:
    r = json.load(open(path)); by = {s["frame"]: s for s in r["cars"][0]["samples"]}
    obs, ok = [], []
    for l in labels:
        s = by.get(l["frame"]); o = bool(s and s["observed"])
        obs.append(o); ok.append(o and math.dist((s["x"], s["y"]), (l["x"], l["y"])) <= .75 * max(*l["bbox"][2:], 12))
    obs, ok = np.array(obs), np.array(ok)
    print(f"{path.split('/')[-2]:34s}{r['timing']['median_ms']:7.1f}{obs.mean():9.3f}{ok.sum()/max(1,obs.sum()):10.3f}{ok.mean():8.3f}{ok[far].mean():9.3f}")
