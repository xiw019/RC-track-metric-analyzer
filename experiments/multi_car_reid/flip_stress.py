"""Random turned-over-car scenes. Count wrong frames and recoveries per source tree.

Usage: python flip_stress.py <repo or src root> [<other root> ...]
Each root must hold the src package of one version of the tracker.
"""
import sys, math, importlib, cv2, numpy as np
roots = sys.argv[1:]
H, W = 240, 480
ROAD = np.full((H, W, 3), 45, np.uint8)
PAINTS = [(146, 140, 245), (130, 235, 126), (220, 220, 220), (235, 150, 90), (90, 200, 230)]
UNDER = (95, 95, 100)

def draw(img, x, y, color, w=18, h=10, angle=0):
    cv2.fillPoly(img, [cv2.boxPoints(((x, y), (w, h), angle)).astype(np.int32)], color)

def scene(seed):
    rng = np.random.default_rng(seed)
    paint = PAINTS[rng.integers(len(PAINTS))]
    t0, dur = int(rng.integers(12, 25)), int(rng.integers(6, 21))
    y = float(rng.uniform(60, 120)); speed = float(rng.uniform(4, 7))
    stop = 60 + speed*t0
    # Distractor: same paint (or a near paint), passes close to the flip point.
    near = paint if rng.random() < .7 else tuple(int(np.clip(c + rng.integers(-25, 26), 0, 255)) for c in paint)
    off = float(rng.uniform(12, 35)) * (1 if rng.random() < .5 else -1)
    vb = float(rng.uniform(5, 8)); tb = t0 + rng.integers(0, dur)
    others = [p for p in PAINTS if p != paint]
    far = [(40 + 380*rng.random(), 200 + 20*rng.random(), others[k % len(others)]) for k in range(2)]
    def at(t):
        if t < t0: a = (60 + speed*t, y, paint, 18, 10, 0)
        elif t <= t0 + dur:
            k = t - t0
            a = (stop, y, UNDER if k % 4 in (1, 2) else paint, 18 - 6*(k % 2), 10 + 4*(k % 2), 35*k)
        else: a = (stop + speed*(t - t0 - dur), y, paint, 18, 10, 0)
        b = (stop + vb*(tb - t), y + off, near, 18, 10, 0)
        return a, b
    return at, far, t0 + dur

def frame(a, b, far):
    img = ROAD.copy()
    for x, y, c in far: draw(img, x, y, c)
    if -20 < b[0] < W + 20: draw(img, *b)
    draw(img, *a)
    return img

def load(root):
    for m in [k for k in sys.modules if k == 'src' or k.startswith('src.')]: del sys.modules[m]
    sys.path.insert(0, root); mod = importlib.import_module('src.core.traffic'); sys.path.pop(0); return mod

for root in roots:
    T = load(root).TrafficTracker
    wrong = recovered = scenes = 0; bad = 0
    for seed in range(60):
        at, far, landed = scene(seed)
        a, b = at(0)
        boxes = [(a[0]-9, a[1]-5, 18, 10)] + [(x-9, y-5, 18, 10) for x, y, _ in far]
        tr = T.try_create(frame(a, b, far), boxes, ROAD, 60.)
        if tr is None: continue
        scenes += 1; w = 0; late = []
        for t in range(1, landed + 25):
            a, b = at(t)
            row = tr.update(frame(a, b, far), t)[0]
            if row.observed and math.dist(row.point, b[:2]) < math.dist(row.point, a[:2]):
                w += 1
            if t >= landed + 12: late.append(row.observed and math.dist(row.point, a[:2]) < 8)
        wrong += w; bad += w > 0; recovered += all(late)
    print(f'{root}: {scenes} scenes, wrong frames {wrong}, scenes with a wrong frame {bad}, recovered after landing {recovered}')
