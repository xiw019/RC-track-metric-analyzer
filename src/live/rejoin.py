"""Return missing cars to bodies that no tracked car explains.

The trackers accept a return only when the car looks unlike every other
selected car. Two white cars never meet that rule. Here the cars that are
still tracked leave the choice, so a car has to differ only from the other
missing cars.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ..core.foreground import Foreground
from ..core.reid import describe_box
from ..core.tracker_factory import REJOIN_POINTS

CONFIRM_SECONDS = .15   # a body must move this long before it can be a car
MISSING_SECONDS = .12   # the trackers handle shorter gaps themselves
VIEWS = 14              # remembered looks for each car
SIMILAR = .80           # the least agreement with a remembered look
MARGIN = .035           # the lead over another missing car
FOREIGN = .08           # a body may not look this much more like another car
STRIDE = 26             # the longest step in 1280 px pictures at 60 fps


@dataclass(eq=False)
class _Body:
    """One moving object, followed for as long as nothing is ambiguous."""
    path: list = field(default_factory=list)    # (index, point, box)
    looks: list = field(default_factory=list)   # (size, vector), largest first

    @property
    def last(self):
        return self.path[-1]

    def expected(self, index):
        (t, point, _) = self.last
        k = max(0, len(self.path) - 4)
        if k == len(self.path) - 1:
            return point
        t0, old, _ = self.path[k]
        return tuple(p + (p - q) / (t - t0) * (index - t) for p, q in zip(point, old))

    def see(self, index, region, vector):
        self.path.append((index, region.point, region.box))
        if vector is not None:
            self.looks.append((region.size, vector))
            self.looks.sort(key=lambda look: -look[0])
            del self.looks[6:]


class Rejoin:
    def __init__(self, image, boxes, background, fps, allowed=None):
        self.foreground = Foreground(background)
        self.fps = fps
        self.allowed = allowed
        self.scale = background.shape[1] / 1280
        self.stride = STRIDE * self.scale * 60 / fps
        self.held: dict[int, _Body] = {}
        self.bodies: list[_Body] = []
        self.foreground.extract(image)
        self.views = [[self._look(image, tuple(map(int, box)))] for box in boxes]

    def _look(self, image, box):
        return describe_box(image, self.foreground.gain, box)

    def _follow(self, image, index, regions):
        """Extend each body by its one plausible region. End it when unsure."""
        pairs = {}
        for body in self.bodies:
            t, point, box = body.last
            size = max(box[2:])
            # A new body has no speed yet, so allow the longest step.
            reach = (self.stride if len(body.path) == 1 else max(6 * self.scale, .8 * size)) * (index - t)
            expected = body.expected(index)
            near = [r for r in regions if math.dist(r.point, expected) < reach and .4 < r.size / size < 2.5]
            if len(near) == 1:
                pairs.setdefault(id(near[0]), []).append(body)
        bodies = []
        for region in regions:
            # Short leftovers never block a body that was followed for longer.
            claims = sorted(pairs.get(id(region), []), key=lambda b: (-len(b.path), -b.last[0]))
            unsure = len(claims) > 1 and len(claims[1].path) >= 4
            body = claims[0] if claims and not unsure else _Body()
            largest = not body.looks or region.size > .9 * body.looks[0][0]
            vector = region.embedding(image, self.foreground.gain) if largest or index % 5 == 0 else None
            body.see(index, region, vector)
            bodies.append(body)
        kept = [b for b in self.bodies if b not in bodies and index - b.last[0] <= 3]
        self.bodies = bodies + kept
        return bodies

    def _similarity(self, car, body):
        bank = np.array(self.views[car])
        return float(np.mean([(bank @ vector).max() for _, vector in body.looks]))

    def _learn(self, car, body, taken):
        if body.looks and body.looks[0][0] >= 14 * self.scale:
            vector = body.looks[0][1]
            own = float((np.array(self.views[car]) @ vector).max())
            rest = max((float((np.array(views) @ vector).max())
                        for k, views in enumerate(self.views) if k != car), default=0.)
            if SIMILAR <= own < .97 and own > rest:
                if len(self.views[car]) >= VIEWS:
                    del self.views[car][1]
                self.views[car].append(vector)

    def update(self, image, index, cars) -> dict[int, _Body]:
        """cars: the samples of every car so far. Returns bodies for missing cars."""
        regions = [r for r in self.foreground.extract(image)
                   if self.allowed is None or self.allowed(r.point)]
        bodies = self._follow(image, index, regions)
        owned, missing = set(), {}
        for i, samples in enumerate(cars):
            row = samples[-1]
            if row['observed']:
                here = row['x'], row['y']
                reach = max(10 * self.scale, .6 * max(row['bbox'][2:]))
                at = [b for b in bodies if math.dist(b.last[1], here) < reach]
                owned.update(at)
                if len(at) == 1 and index % 8 == 0:
                    self._learn(i, at[0], owned)
                continue
            back = len(samples) - 1
            while back and not samples[back]['observed']:
                back -= 1
            if row['frame'] - samples[back]['frame'] >= MISSING_SECONDS * self.fps:
                missing[i] = samples[back]
        # A returned car stays on its body while the tracker does not see it.
        self.held = {i: body for i, body in self.held.items()
                     if not cars[i][-1]['observed'] and body in bodies and body not in owned}
        found = dict(self.held)
        owned.update(found.values())
        missing = {i: seen for i, seen in missing.items() if i not in found}
        if not missing:
            return found
        scores = {}
        minimum = max(REJOIN_POINTS, CONFIRM_SECONDS * self.fps)
        for body in bodies:
            if body in owned or len(body.path) < minimum or not body.looks:
                continue
            start, first, box = body.path[0]
            size = max(b[2] if b[2] > b[3] else b[3] for _, _, b in body.path)
            if math.dist(first, body.last[1]) < max(size, 8 * self.scale):
                continue
            looks = None
            for i, seen in missing.items():
                before = [p for t, p, _ in body.path if t <= seen['frame']]
                # A body that was apart from the car while the car was seen is another body.
                if before and math.dist(before[-1], (seen['x'], seen['y'])) > 1.2 * size:
                    continue
                later = next((t, p) for t, p, _ in body.path if t > seen['frame'])
                gap = later[0] - seen['frame']
                if math.dist(later[1], (seen['x'], seen['y'])) > 3 * size + gap * self.stride:
                    continue
                if looks is None:
                    looks = [self._similarity(k, body) for k in range(len(cars))]
                if looks[i] >= SIMILAR and looks[i] > max(looks) - FOREIGN:
                    scores[i, body] = looks[i]
        for (i, body), score in scores.items():
            rivals = [s for (k, other), s in scores.items() if (k == i) != (other is body)]
            if all(score - s >= MARGIN for s in rivals):
                found[i] = self.held[i] = body
        return found
