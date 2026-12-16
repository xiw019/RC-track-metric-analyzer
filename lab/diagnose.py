"""Find likely tracking errors without ground truth.

Each check marks frames where the output cannot be physically right:
  teleport  an observed car moves faster than MAX_BODIES_S between consecutive frames
  fast_return  the same after a gap
Body length is the larger box side of the two samples, so perspective cancels.
  merged    two selected cars are observed on the same body for several frames
Coverage and gaps say how often a car is measured at all.

    python -m lab.diagnose runs/cup/tracks.json [--events 20]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# A Mini-Z is about 0.1 m long and rarely exceeds 6 m/s: about 60 body lengths
# per second. Allow 90 so that box noise and perspective never raise an event.
MAX_BODIES_S = 90.
MERGE = .45         # centres closer than this many body lengths
MERGE_FRAMES = 6


def _size(car, boxes):
    return max(boxes[car["id"]][2:])


def diagnose(result: dict) -> dict:
    fps = result["fps"]
    boxes = result["boxes"]
    report, events = [], []
    tracks = []
    for car in result["cars"]:
        s = car["samples"]
        size = _size(car, boxes)
        obs = np.array([r["observed"] for r in s])
        xy = np.array([[r["x"], r["y"]] for r in s])
        sizes = np.array([max(r["bbox"][2:]) for r in s])
        frames = np.array([r["frame"] for r in s])
        tracks.append((obs, xy, size))
        # Gaps: runs of unobserved samples.
        gaps, run = [], 0
        for o in obs:
            if o:
                if run:
                    gaps.append(run)
                run = 0
            else:
                run += 1
        if run:
            gaps.append(run)
        teleports = fast = 0
        idx = np.flatnonzero(obs)
        for a, b in zip(idx[:-1], idx[1:]):
            speed = math.dist(xy[a], xy[b]) / max(sizes[a], sizes[b], 1.) / ((b - a) / fps)
            if speed <= MAX_BODIES_S:
                continue
            kind = "teleport" if b == a + 1 else "fast_return"
            teleports += kind == "teleport"
            fast += kind == "fast_return"
            events.append(dict(kind=kind, car=car["id"], frame=int(frames[b]), gap=int(b - a - 1),
                               bodies_per_s=round(float(speed), 1)))
        report.append(dict(car=car["id"], coverage=round(float(obs.mean()), 3), gaps=len(gaps),
                           longest_gap_s=round(max(gaps, default=0) / fps, 2), teleports=teleports,
                           fast_returns=fast))
    merged = 0
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            (oi, pi, si), (oj, pj, sj) = tracks[i], tracks[j]
            close = oi & oj & (np.linalg.norm(pi - pj, axis=1) < MERGE * min(si, sj))
            run = 0
            for k, c in enumerate(close):
                run = run + 1 if c else 0
                if run == MERGE_FRAMES:
                    merged += 1
                    events.append(dict(kind="merged", car=i, other=j,
                                       frame=int(result["cars"][i]["samples"][k]["frame"])))
    total = dict(coverage=round(float(np.mean([r["coverage"] for r in report])), 3),
                 teleports=sum(r["teleports"] for r in report),
                 fast_returns=sum(r["fast_returns"] for r in report), merged=merged,
                 suspect_per_min=round((sum(r["teleports"] + r["fast_returns"] for r in report) + merged)
                                       / ((result["end"] - result["start"] + 1) / fps / 60), 2))
    return dict(engine=result["engine"], timing=result["timing"], total=total, cars=report,
                events=sorted(events, key=lambda e: e["frame"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--events", type=int, default=15)
    a = p.parse_args()
    d = diagnose(json.loads(a.tracks.read_text()))
    (a.tracks.parent / "diagnosis.json").write_text(json.dumps(d, indent=1))
    print(f"engine {d['engine']}  timing {d['timing']['median_ms']:.1f} ms  total {d['total']}")
    for r in d["cars"]:
        print("  ", r)
    for e in d["events"][:a.events]:
        print("   event", e)


if __name__ == "__main__":
    main()
