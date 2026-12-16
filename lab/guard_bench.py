"""Stress the identity guard with swaps injected where cars really were close.

    python -m lab.guard_bench tune.json test.json   (needs online_feats.npz beside each, see reid_online)

The margin is chosen on the first clip and reported on the second.
"""
import itertools, json, math, sys
from pathlib import Path
import numpy as np
from .identity_guard import replay



def encounters(r, lo, hi, every=1.5):
    """(time, i, j) at the closest point of passes nearer than 2 body lengths."""
    out = []
    for i, j in itertools.combinations(range(len(r["cars"])), 2):
        A, B = r["cars"][i]["samples"], r["cars"][j]["samples"]
        best = None
        for k, (a, b) in enumerate(zip(A, B)):
            t = k / r["fps"]
            d = math.dist((a["x"], a["y"]), (b["x"], b["y"])) / max(*a["bbox"][2:], *b["bbox"][2:]) if a["observed"] and b["observed"] else 99
            if d < 2 and lo < t < hi:
                if best is None or t - best[3] > every:
                    if best: out.append((best[1], best[2], i, j))
                    best = [t, d, t, t]
                elif d < best[1]: best[1], best[2] = d, t
                best[3] = t
        if best: out.append((best[1], best[2], i, j))
    return sorted((t, i, j) for d, t, i, j in out)


def trial(X, car, t, n, margin, swap=None):
    track = car.copy()
    if swap:
        t0, i, j = swap; late = t >= t0
        track[late & (car == i)], track[late & (car == j)] = j, i
    g, h = replay(X, track, t, n, margin)
    good = np.arange(n)
    if swap: swapped = good.copy(); swapped[[i, j]] = [j, i]
    ok = [bool((o == (swapped if swap and T > t0 else good)).all()) for T, o in h]
    if not swap: return dict(false=len(g.events), ok=np.mean(ok))
    after = [(T, k) for (T, _), k in zip(h, ok) if T > t0]
    fixed = next((T - t0 for q, (T, k) in enumerate(after) if all(x for _, x in after[q:])), None)
    return dict(fixed=fixed, before=all(k for (T, _), k in zip(h, ok) if T <= t0), events=len(g.events))


def summary(rows):
    f = [r["fixed"] for r in rows if r["fixed"] is not None]
    return f"{len(f)}/{len(rows)} fixed, delay median {np.median(f):.1f}s p90 {np.percentile(f, 90):.1f}s" if f else f"0/{len(rows)} fixed"


def main():
    clips = []
    for p in sys.argv[1:3]:
        r = json.loads(Path(p).read_text()); d = np.load(Path(p).parent / "online_feats.npz")
        dim = d["X"].shape[1] - 384
        e = encounters(r, 12, 110); rng = np.random.default_rng(0)
        pick = sorted(rng.choice(len(e), min(24, len(e)), replace=False))
        print(Path(p).parent.name, f"{len(e)} real close passes, testing {len(pick)}")
        clips.append((r, d, dim, [e[k] for k in pick], [(t, i, j) for t, i, j in encounters(r, 3, 10)][:6]))
    for name in ("describe", "describe+dino"):
        best = None
        for m in (1., 2., 3., 5.):
            r, d, dim, e, _ = clips[0]; X = d["X"][:, :dim] if name == "describe" else d["X"]; n = len(r["cars"])
            c = trial(X, d["car"], d["t"], n, m); rows = [trial(X, d["car"], d["t"], n, m, s) for s in e]
            print(f"  tune {name:14s} margin {m}: clean false changes {c['false']}, {summary(rows)}", flush=True)
            key = (c["false"], -sum(x["fixed"] is not None for x in rows), np.mean([x["fixed"] or 60 for x in rows]))
            if best is None or key < best[0]: best = (key, m)
        m = best[1]; r, d, dim, e, early = clips[1]; X = d["X"][:, :dim] if name == "describe" else d["X"]; n = len(r["cars"])
        c = trial(X, d["car"], d["t"], n, m); rows = [trial(X, d["car"], d["t"], n, m, s) for s in e]
        print(f"HELD-OUT {name}, margin {m}: clean false changes {c['false']}, {summary(rows)}")
        if early: print("   swaps inside the 10 s warm-up:", summary([trial(X, d["car"], d["t"], n, m, s) for s in early]), flush=True)


if __name__ == "__main__":
    main()
