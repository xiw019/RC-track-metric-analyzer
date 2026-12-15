"""Keep only unique visual detections supported by local motion on both sides."""
import math

from ..joint_tracker import MotionIMM


def kalman_forecast(history, frame):
    """Predict a short camera-space search window. Do not update on predictions."""
    start, x, y = history[0]
    model = MotionIMM((x, y))
    for n, x, y in history[1:]:
        if n - start > 2:
            model = MotionIMM((x, y))
        else:
            model.predict(n - start)
            model.correct((x, y))
        start = n
    steps = frame - start
    return (*model.predict(steps), steps)


def _point(row):
    return row["x"], row["y"]


def _confirmed(left, middle, right):
    """A candidate cannot create its own evidence across a long blind segment."""
    if not (left and right and left["observed"] and right["observed"]):
        return False
    if right.get("state") in ("initialized", "corrected") or len(middle) > 10:
        return False
    if right["frame"] - left["frame"] != len(middle) + 1:
        return False
    hits = [r.get("recovery") for r in middle]
    if not all(h and h["score"] >= .55 for h in hits):
        return False
    if sum(h["score"] for h in hits)/len(hits) < (.8 if len(hits) == 1 else .77):
        return False
    scale = max(8., max(left["bbox"][2:] + right["bbox"][2:]))
    path = [_point(left), *map(_point, hits), _point(right)]
    chord = math.dist(path[0], path[-1])
    speeds = [math.dist(a, b) for a, b in zip(path, path[1:])]
    if sum(speeds) > 1.45 * chord + .45 * scale or max(speeds) > 2.25 * scale:
        return False
    # A sudden change of direction that jumps back to the original line is
    # often a rail edge or a neighbouring car. Keep it as a proposal only.
    for a, b, c in zip(path, path[1:], path[2:]):
        midpoint = ((a[0]+c[0])*.5, (a[1]+c[1])*.5)
        if math.dist(b, midpoint) > max(4., scale * (.23 if len(hits) == 1 else .39)):
            return False
    return True


def promote(cars, start_at=0):
    """Promote bracketed runs only after all cars have passed collision checks."""
    count = 0
    for car in cars:
        left, gap = None, []
        for row in car["samples"]:
            if row["frame"] < start_at or row.get("state") in ("initialized", "corrected"):
                left, gap = None, []
                if row["frame"] < start_at:
                    continue
            if not row["observed"]:
                gap.append(row)
                continue
            if gap and _confirmed(left, gap, row):
                for candidate in gap:
                    hit = candidate["recovery"]
                    candidate.update(original_state=candidate["state"], state="rf-confirmed",
                                     observed=True, x=hit["x"], y=hit["y"], bbox=hit["bbox"])
                    count += 1
            gap, left = [], row
    return count
