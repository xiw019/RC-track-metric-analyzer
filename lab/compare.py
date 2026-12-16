"""Score tracks against a reference track set (ground truth or a checked SAM run).

Per reference frame and car:
  correct  observed within TOL reference body lengths of the reference centre
  swapped  observed on another reference car instead
  wrong    observed elsewhere (floor, rail, spectator)
  missed   not observed although the reference sees the car
ID switches count entries into "swapped".

    python -m lab.compare runs/ref/tracks.json runs/a/tracks.json runs/b/tracks.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

TOL = .75


def score(ref: dict, run: dict) -> dict:
    by_frame = [{s["frame"]: s for s in c["samples"]} for c in run["cars"]]
    counts = dict(correct=0, swapped=0, wrong=0, missed=0)
    ref_frame = [{s["frame"]: s for s in c["samples"] if s["observed"]} for c in ref["cars"]]
    switches = 0
    per_car = []
    for c, rc in enumerate(ref["cars"]):
        cc = dict(correct=0, swapped=0, wrong=0, missed=0)
        previous = None
        for r in rc["samples"]:
            if not r["observed"]:
                continue
            f = r["frame"]
            if f not in by_frame[c]:
                continue  # a strided run did not process this frame
            s = by_frame[c][f]
            size = max(r["bbox"][2:])
            if not s["observed"]:
                kind = "missed"
            elif math.dist((s["x"], s["y"]), (r["x"], r["y"])) <= TOL * max(size, 8):
                kind = "correct"
            else:
                kind = "wrong"
                for o, oc in enumerate(ref["cars"]):
                    if o == c:
                        continue
                    other = ref_frame[o].get(f)
                    if other and math.dist((s["x"], s["y"]), (other["x"], other["y"])) <= TOL * max(max(other["bbox"][2:]), 8):
                        kind = "swapped"
                        break
            if kind == "swapped" and previous != "swapped":
                switches += 1
            previous = kind
            cc[kind] += 1
        total = max(sum(cc.values()), 1)
        per_car.append({k: round(v / total, 3) for k, v in cc.items()})
        for k in counts:
            counts[k] += cc[k]
    total = max(sum(counts.values()), 1)
    return dict(engine=run["engine"], ms=round(run["timing"]["median_ms"], 1),
                **{k: round(v / total, 3) for k, v in counts.items()}, id_switches=switches, cars=per_car)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--cars", action="store_true", help="Also print per-car rates")
    a = p.parse_args()
    ref = json.loads(a.reference.read_text())
    print(f"{'engine':18s} {'ms/frame':>8s} {'correct':>8s} {'swapped':>8s} {'wrong':>8s} {'missed':>8s} {'switches':>8s}")
    for path in a.runs:
        s = score(ref, json.loads(path.read_text()))
        print(f"{s['engine']:18s} {s['ms']:8.1f} {s['correct']:8.3f} {s['swapped']:8.3f} {s['wrong']:8.3f} "
              f"{s['missed']:8.3f} {s['id_switches']:8d}")
        if a.cars:
            for i, c in enumerate(s["cars"]):
                print(f"    car {i}: {c}")


if __name__ == "__main__":
    main()
