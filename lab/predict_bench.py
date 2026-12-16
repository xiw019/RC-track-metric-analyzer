"""How well can a lost car's position be predicted after k frames?

Test cases are clean runs (observed every frame, no other car within 2 body
lengths) from the second half of a recording. Each predictor sees the
last H positions and must give the position k frames later.

  constant-velocity   median velocity of the last 5 frames, straight line
  imm                 Studio's MotionIMM (constant velocity + coordinated turn)
  flow-field          a velocity field learned from where all cars drove in the
                      first half (no calibration). Integrate it with the car's
                      own speed, so a prediction follows the bends of the track.
  flow+cv             flow direction, speed decaying to the field's typical speed

    python -m lab.predict_bench runs/x/tracks.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.core.joint_tracker import MotionIMM

CELL = 24  # px


class FlowField:
    def __init__(self, tracks, shape=(1080, 1920), cell=CELL):
        self.cell = cell
        h, w = shape[0] // cell + 1, shape[1] // cell + 1
        # Directions are axial in lanes driven both ways? Races run one way, so keep the sign.
        self.v = np.zeros((h, w, 2))
        self.n = np.zeros((h, w))
        self.speed = np.zeros((h, w))
        for xy in tracks:
            d = xy[2:] - xy[:-2]
            for p, v in zip(xy[1:-1], d / 2):
                sp = np.linalg.norm(v)
                if sp < .3:
                    continue
                i, j = int(p[1]) // cell, int(p[0]) // cell
                self.v[i, j] += v / sp
                self.speed[i, j] += sp
                self.n[i, j] += 1
        ok = self.n > 0
        self.speed[ok] /= self.n[ok]
        # Smooth: average with neighbours so sparse cells still have a direction.
        from scipy.ndimage import uniform_filter
        vx, vy = (uniform_filter(self.v[..., k], 3) for k in range(2))
        self.dir = np.stack([vx, vy], -1)
        norm = np.linalg.norm(self.dir, axis=-1, keepdims=True)
        self.valid = norm[..., 0] > .5 / 9
        self.dir = np.where(norm > 0, self.dir / np.maximum(norm, 1e-9), 0)
        self.sp = uniform_filter(self.speed, 3) / np.maximum(uniform_filter(ok.astype(float), 3), 1e-9)

    def at(self, p):
        i, j = int(p[1]) // self.cell, int(p[0]) // self.cell
        if not (0 <= i < self.dir.shape[0] and 0 <= j < self.dir.shape[1]) or not self.valid[i, j]:
            return None, None
        return self.dir[i, j], self.sp[i, j]

    def roll(self, p, v, k, blend_speed=False):
        p = np.array(p, float)
        v = np.array(v, float)
        speed = np.linalg.norm(v)
        for step in range(k):
            d, s = self.at(p)
            if d is None:
                p = p + v
                continue
            # Keep momentum: blend the car's heading towards the field direction.
            heading = v / max(np.linalg.norm(v), 1e-9)
            heading = .6 * heading + .4 * d
            heading /= max(np.linalg.norm(heading), 1e-9)
            if blend_speed:
                speed = .97 * speed + .03 * s
            v = heading * speed
            p = p + v
        return p


def runs(result, start_frac=.5, min_len=90):
    cars = result["cars"]
    n = len(cars[0]["samples"])
    out = []
    for c in cars:
        s = c["samples"]
        run = []
        for k in range(int(n * start_frac), n):
            r = s[k]
            L = max(r["bbox"][2:])
            alone = all(not o["samples"][k]["observed"] or o is c or
                        math.dist((o["samples"][k]["x"], o["samples"][k]["y"]), (r["x"], r["y"])) > 2 * L
                        for o in cars)
            if r["observed"] and alone:
                run.append((r["x"], r["y"], L))
            else:
                if len(run) >= min_len:
                    out.append(np.array(run))
                run = []
        if len(run) >= min_len:
            out.append(np.array(run))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", type=Path)
    a = p.parse_args()
    result = json.loads(a.tracks.read_text())
    fps = result["fps"]
    n = len(result["cars"][0]["samples"])
    train = [np.array([(s["x"], s["y"]) for s in c["samples"][:n // 2] if s["observed"]]) for c in result["cars"]]
    field = FlowField(train)
    test = runs(result)
    horizons = [6, 15, 30, 60]
    H = 10
    errs = {m: {k: [] for k in horizons} for m in ("constant-velocity", "imm", "flow-field", "flow+speed")}
    for run in test:
        xy, L = run[:, :2], run[:, 2]
        for t0 in range(H, len(run) - max(horizons), 5):
            hist = xy[t0 - H:t0 + 1]
            v = np.median(np.diff(hist[-6:], axis=0), axis=0)
            imm = MotionIMM(tuple(hist[0]), float(L[t0]), fps)
            for q in hist[1:]:
                imm.predict(1.)
                imm.correct(tuple(q))
            for k in horizons:
                truth = xy[t0 + k]
                scale = L[t0 + k]
                cv = hist[-1] + v * k
                m = MotionIMM.__new__(MotionIMM)
                m.__dict__ = {kk: (vv.copy() if hasattr(vv, "copy") else vv) for kk, vv in imm.__dict__.items()}
                m.predict(float(k))
                for name, pred in (("constant-velocity", cv), ("imm", np.array(m.position)),
                                   ("flow-field", field.roll(hist[-1], v, k)),
                                   ("flow+speed", field.roll(hist[-1], v, k, True))):
                    errs[name][k].append(np.linalg.norm(pred - truth) / scale)
    print(f"{len(test)} clean runs. Median error in body lengths (share within 1.5 body lengths):")
    print(f"{'predictor':20s}" + "".join(f"{f'{k / fps:.2f} s':>18s}" for k in horizons))
    for name, e in errs.items():
        print(f"{name:20s}" + "".join(f"{np.median(e[k]):8.2f} ({np.mean(np.array(e[k]) < 1.5):4.0%})   " for k in horizons))


if __name__ == "__main__":
    main()
