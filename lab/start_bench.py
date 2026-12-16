"""How often does each engine accept automatically found cars, and what follows?

    python -m lab.start_bench VIDEO --starts 24 --frames 900 --out runs/starts
Engine auto is what Studio does by default. An engine that refuses is followed by JointTracker.
"""
import argparse, json
from pathlib import Path
import numpy as np
from . import engines
from .run import track
from .session import metadata, open_session

p = argparse.ArgumentParser(); p.add_argument("video", type=Path); p.add_argument("--starts", type=int, default=24)
p.add_argument("--frames", type=int, default=900); p.add_argument("--out", type=Path, required=True)
p.add_argument("--engines", nargs="+", default=["auto", "mixed-learn"])
a = p.parse_args(); last = metadata(a.video)["frames"] - a.frames - 10; a.out.mkdir(parents=True, exist_ok=True)
acc = {e: 0 for e in a.engines}; cov = {e: [] for e in a.engines + ["joint"]}; n = 0
for s0 in np.linspace(600, last, a.starts, dtype=int):
    try: s = open_session(a.video, int(s0), a.frames, max_cars=8)
    except Exception as e: print(s0, "no session:", e); continue
    if len(s.boxes) < 2: print(s0, len(s.boxes), "cars, skipped"); continue
    n += 1; row = []
    for e in a.engines:
        if engines.ENGINES[e](s) is None: row.append(f"{e}: refused"); continue
        r = track(s, e); acc[e] += 1; c = [np.mean([q["observed"] for q in k["samples"]]) for k in r["cars"]]
        cov[e] += c; row.append(f"{e}: {np.mean(c):.3f}/{min(c):.3f}")
        (a.out / f"{s0}_{e}").mkdir(exist_ok=True); (a.out / f"{s0}_{e}" / "tracks.json").write_text(json.dumps(r))
    if "refused" in row[0]:
        r = track(s, "joint"); c = [np.mean([q["observed"] for q in k["samples"]]) for k in r["cars"]]; cov["joint"] += c; row.append(f"joint: {np.mean(c):.3f}/{min(c):.3f}")
    print(s0, len(s.boxes), "cars | mean/worst coverage", " | ".join(row), flush=True)
print(f"accepted of {n}:", acc); print("mean car coverage when run:", {k: (round(float(np.mean(v)), 4), len(v)) for k, v in cov.items() if v})
