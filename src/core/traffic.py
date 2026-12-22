"""Shared foreground tracking for small cars on a dark, fixed course.

Other cars provide evidence of occlusion even when only one car is selected.
Only the selections receive identities. Fall back to the general trackers
when the reference frame does not separate the cars from the track.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
import math
from threading import local

import cv2
import numpy as np

from .hybrid_tracker import BBox, HybridTrackSample, Point
from .joint_tracker import _assign
from .appearance import FIT_SECONDS, Learner, _Chain, link_unique, mean_unit
from .reid import IdentityGallery, describe


_CLEAR_AREA_FRACTION = .44
_MATCH_LIMIT = 1.08
_MAX_RUNS = 10


@dataclass
class _Region:
    point: Point
    box: BBox
    area: int
    contrast: float
    paint: Point
    split: bool = False
    vector: np.ndarray | None = field(default=None, repr=False, compare=False)
    size: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        self.size = max(self.box[2:])

    def embedding(self, image, gain):
        # A region lives for one frame. Several rules may ask for its vector.
        if self.vector is None:
            x, y, w, h = self.box
            roi = np.s_[y:y+h, x:x+w]
            self.vector = describe(image[roi], gain[roi] > 20)
        return self.vector


def _measure(point, box, colors, gains, split=False):
    # Normalize channel differences by foreground contrast. When motion
    # blurs the car into the road, both decrease in roughly the same ratio.
    b, g, r = map(float, colors.mean(axis=0))
    contrast = float(gains.mean())
    scale = 100 / max(55., contrast)
    return _Region(point, box, len(gains), contrast, ((b-g)*scale, (r-g)*scale), split)


class _Foreground:
    """Reuse the same three work images for the lifetime of one tracker."""
    def __init__(self, background):
        self.road = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
        self.buffers = tuple(np.empty_like(self.road) for _ in range(3))
        self.gain = self.buffers[1]
        self.kernel = np.ones((3, 3), np.uint8)
        self._scratch = local()

    def images(self, image, out=None):
        """Gray, gain and mask of one frame. Without out, new images are made."""
        gray, gain, mask = out or (None, None, None)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY, dst=gray)
        gain = cv2.subtract(gray, self.road, dst=gain)
        # A white car also darkens some squares on a checkered grid. Include
        # both signs for shape, but use only brighter pixels for body paint.
        mask = cv2.absdiff(gray, self.road, dst=mask)
        cv2.threshold(mask, 32, 255, cv2.THRESH_BINARY, dst=mask)
        # Opening followed by closing shares two consecutive dilations.
        cv2.erode(mask, self.kernel, dst=mask)
        cv2.dilate(mask, self.kernel, iterations=2, dst=mask)
        cv2.erode(mask, self.kernel, dst=mask)
        return gray, gain, mask

    def prepare(self, image, images=None):
        """Prepare one frame while the tracker consumes the previous frame.

        Only gain and regions outlive this call. Each worker can therefore
        reuse its own gray image and mask without touching queued results.
        """
        if images is None:
            if not hasattr(self._scratch, 'buffers'):
                self._scratch.buffers = (np.empty_like(self.road), None, np.empty_like(self.road))
            images = self.images(image, self._scratch.buffers)
        gray, gain, mask = images
        return gain, _regions(image, self.road, gray, gain, mask)

    def extract(self, image, prepared=None):
        """Regions of one frame, from prepare() for this image if given."""
        if prepared is None:
            prepared = self.prepare(image, self.images(image, self.buffers))
        self.gain, regions = prepared
        return regions


def _regions(image, road, gray, gain, mask):
    regions = []
    # The pixel limits were set on 1920 px recordings. In a smaller copy of
    # the same scene a distant car covers fewer pixels, so scale them.
    scale = min(1., gray.shape[1] / 1920.)
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = box = cv2.boundingRect(contour)
        if (w < 4*scale or h < 3*scale or w*h < 40*scale**2 or max(w, h) > .14*gray.shape[1]
                or w > 7*h or h > 3*w):
            continue
        roi = np.s_[y:y+h, x:x+w]
        # Masked means in OpenCV avoid copies of the body pixels.
        body = cv2.bitwise_and(cv2.compare(gain[roi], 20, cv2.CMP_GT),
                               cv2.compare(gray[roi], 78, cv2.CMP_GT))
        area = cv2.countNonZero(body)
        if area < max(10*scale**2, .1*w*h) or cv2.mean(road[roi], body)[0] > 143:
            continue
        b, g, r, _ = cv2.mean(image[roi], body)
        contrast = cv2.mean(gain[roi], body)[0]
        k = 100 / max(55., contrast)
        regions.append(_Region((x+w/2, y+h/2), box, area, contrast, ((b-g)*k, (r-g)*k)))
    return regions


def _split(region, image, gain, car=None):
    """Separate touching bodies by position, optionally guided by a known paint color."""
    if car is not None:
        delta = np.subtract(car.paint, region.paint)
        if math.hypot(*car.paint) < 25 or np.linalg.norm(delta) < 25:
            return []
    x, y, w, h = region.box
    # Include darker paint when a brighter neighbor raises the average contrast.
    threshold = (.35 if car is not None else .75) * region.contrast
    rows, cols = np.where(gain[y:y+h, x:x+w] > max(32, threshold))
    if len(rows) < 20:
        return []
    pixels = np.column_stack((x+cols, y+rows))
    if car is None:
        offsets = pixels - pixels.mean(axis=0)
        axis = np.linalg.eigh(offsets.T @ offsets)[1][:, -1]
        group = offsets @ axis < 0
        features = pixels
    else:
        u, v = pixels.T
        colors = image[v, u].astype(float)
        paint = (colors[:, [0, 2]] - colors[:, 1:2]) * 100 / np.maximum(55., gain[v, u, None])
        group = (paint - region.paint) @ delta > 0
        # Give half a body width the same scale as a full channel difference.
        features = np.column_stack((pixels * (200 / region.size), paint))
    for _ in range(3):
        if not .24 <= group.mean() <= .76:
            return []
        a, b = features[group].mean(axis=0), features[~group].mean(axis=0)
        group = (features - (a+b)/2) @ (a-b) > 0

    parts = []
    for selected in (group, ~group):
        if selected.sum() < .24*len(group):
            return []
        u, v = pixels[selected].T
        box = int(u.min()), int(v.min()), int(np.ptp(u))+1, int(np.ptp(v))+1
        point = float(u.mean())+.5, float(v.mean())+.5
        parts.append(_measure(point, box, image[v, u], gain[v, u], split=True))
    distance = math.dist(parts[0].point, parts[1].point)
    if car is None:
        return parts if distance > .37*region.size else []
    target, other = parts
    if (distance < .24*car.size or math.dist(target.paint, other.paint) < 45
            or math.dist(target.paint, car.paint) >= np.linalg.norm(delta) or car.cost(target) >= _MATCH_LIMIT):
        return []
    return parts


class _Car:
    def __init__(self, seed, shape, fps):
        self.height, self.width = shape
        self.fps = fps
        # Per-frame distances were set on 60 fps recordings. At a lower frame
        # rate a car covers proportionally more pixels between two frames.
        self.stride = max(1., 60. / fps)
        self.size, self.area, self.contrast = seed.size, seed.area, seed.contrast
        self.paint = self.initial = self.anchor = seed.paint
        self.doubt = 0
        self.evidence = 0.
        # Frame at which another body joined this one, or None.
        self.merged = None
        self.undecided = 0
        self.blocked_until = -1
        self.last, self.box = seed.point, seed.box
        self.velocity = (0., 0.)
        self.last_t = self.streak = 0
        self.pending = None

    def presence(self, point):
        """Relative density of this missing car at a point, uniform within its reach."""
        reach = 2.*self.size + .9*self.size*self.stride*self.gap
        return 0. if math.dist(self.last, point) > reach else 1. / reach**2

    def edge(self, point):
        x, y = point
        return min(x, self.width-x, y, self.height-y)

    def project(self, t):
        self.gap = t - self.last_t
        self.returning = self.gap*self.stride > 3 and self.edge(self.last) < .65*self.size
        self.occluded = not self.returning and self.gap > max(5, round(.18*self.fps))
        self.center = tuple(p + v*min(6, self.gap) for p, v in zip(self.last, self.velocity))
        step = max(6., self.width/210., .8*self.size, math.hypot(*self.velocity))
        self.gate = step * (1. + .43*(self.gap-1))

    def cost(self, region):
        size = region.size / self.size
        area = region.area / self.area
        light = region.contrast / self.contrast
        if (not .31 <= size <= 2. or not .14 <= area <= 2.55 or light > 2.45
                or region.contrast < min(45., .52*self.contrast)):
            return math.inf

        # The seed is immutable. Allow a gradual change in saturation as the
        # viewing angle changes, never an abrupt switch to another livery.
        recent = math.dist(region.paint, self.paint)
        original = math.dist(region.paint, self.initial)
        saturation = math.hypot(*self.paint)
        paint = .8*recent + .2*original
        if (paint > 15 + .53*saturation or
                (original > 19 + .68*math.hypot(*self.initial) and recent > 16 + .3*saturation)):
            return math.inf

        if self.returning:
            reach = self.size + max(self.width/128, .62*self.size)*self.gap*self.stride
            if (self.edge(region.point) > self.size or math.dist(self.last, region.point) > reach
                    or self.gap > .6*self.fps or paint > 7 + .36*saturation or region.split):
                return math.inf
            distance = .48
        elif self.occluded:
            # Once the heading is stale, only the identity classifier can
            # propose a return. Keep the physical reach and scale checks.
            reach = self.gap * max(self.size, 1.5*math.hypot(*self.velocity))
            travel = math.dist(self.last, region.point) / reach
            if (travel > 1 or region.split or not .45 <= area <= 1.8 or
                    not .55 <= size <= 1.8 or paint > 7 + .36*saturation):
                return math.inf
            distance = .65 + .2*travel
        else:
            offset = math.dist(self.center, region.point)
            # A small patch on a checkered line may be just the nose or tail.
            # Avoid resetting velocity to it when it misses the predicted center
            # by more than its own width. Keep clipped views at the image edge.
            fragment = area < _CLEAR_AREA_FRACTION or (size < .7 and area < .8)
            if (self.gap == 1 and not region.split and fragment
                    and offset > region.size and self.edge(region.point) > self.size):
                return math.inf
            distance = offset / self.gate

        return (.8*distance + .095*abs(math.log(size)) + .09*abs(math.log(area))
                + .38*paint/(12 + .43*saturation) + .16*abs(math.log(light)))

    def accept(self, t, region, isolated=False):
        dt = self.gap
        if self.returning or self.occluded:
            # A car already driving along the edge can pass a missing car.
            # First require a clipped box, then motion back into the image.
            previous = self.pending
            x, y, w, h = region.box
            clipped = min(x, self.width-x-w, y, self.height-y-h) <= max(2., .09*self.size)
            self.pending = (t, region) if clipped or self.occluded else None
            if (not previous or previous[0] != t-1 or
                    not 1.5 <= math.dist(previous[1].point, region.point) <= self.size*self.stride):
                return None
            if self.returning and self.edge(region.point) < self.edge(previous[1].point) + 1.5:
                return None
            self.last, self.velocity, dt = previous[1].point, (0., 0.), 1

        self.pending = None
        if self.merged is not None:
            # Two bodies in one region: follow it, but learn no identity from
            # it. Size still follows slowly, as the view distance changes.
            self.velocity = tuple(.4*(p-q)/dt + .6*v for p, q, v in zip(region.point, self.last, self.velocity))
            self.last, self.last_t, self.box, self.streak = region.point, t, region.box, 0
            self.size = .9*self.size + .1*region.size
            self.area = .9*self.area + .1*region.area
            return HybridTrackSample(t, self.last, self.box, "tracked" if self.gap == 1 else "reacquired")
        # A gantry can hide most of the body. Give a fragment less influence
        # on velocity and never teach the identity model from a merged view.
        alpha = .32 if region.area < .50*self.area else .60
        self.velocity = tuple(alpha*(p-q)/dt + (1-alpha)*v
                              for p, q, v in zip(region.point, self.last, self.velocity))
        self.last, self.last_t, self.box = region.point, t, region.box
        clear = not region.split and region.area >= _CLEAR_AREA_FRACTION*self.area
        agrees = clear and math.dist(region.paint, self.anchor) <= 6. + .25*math.hypot(*self.anchor)
        if isolated and agrees:
            # Slow colour memory, taught only when no other body is near.
            self.anchor = tuple(.9*a+.1*b for a, b in zip(self.anchor, region.paint))
        self.streak = self.streak+1 if clear and self.gap == 1 else 0
        if clear:
            self.size = .75*self.size + .25*region.size
            self.area = .8*self.area + .2*region.area
            self.contrast = .8*self.contrast + .2*region.contrast
            # Restore faded paint when a clear run agrees with both the
            # motion prediction and the colour learned in isolation.
            if ((agrees and self.streak >= 3 and math.dist(region.point, self.center) < .3*self.size)
                    or math.dist(region.paint, self.paint) <= 6. + .25*math.hypot(*self.paint)):
                self.paint = tuple(.74*a+.26*b for a, b in zip(self.paint, region.paint))
        state = "tracked" if self.gap == 1 else "reacquired"
        return HybridTrackSample(t, self.last, self.box, state)

    def miss(self, t):
        self.streak = 0
        x, y = self.center
        w, h = self.box[2:]
        point = max(0., min(self.width-1., x)), max(0., min(self.height-1., y))
        box = (max(0., min(self.width-w, x-w/2)), max(0., min(self.height-h, y-h/2)), w, h)
        return HybridTrackSample(t, point, box, "predicted" if self.gap <= 3 else "lost")


class TrafficTracker:
    """Associate one or more selections with a shared field of bright vehicles."""
    @classmethod
    def try_create(cls, image, boxes, background, fps, allowed=None, learn_appearance=False, frame_count=None):
        foreground = _Foreground(background)
        road = foreground.road
        regions = foreground.extract(image)
        plausible = [r for r in regions if r.contrast >= 48 and r.size <= .09*road.shape[1]
                     and r.area >= .23*r.box[2]*r.box[3] and (not allowed or allowed(r.point))]
        if len(plausible) < 3 or np.count_nonzero(foreground.gain > 32) > .18*road.size:
            return None
        seeds = []
        for x, y, w, h in boxes:
            center = x+w/2, y+h/2
            size = max(w, h)
            seed = min(plausible, key=lambda r: math.dist(r.point, center))
            if (seed in seeds or math.dist(seed.point, center) > .36*size
                    or not .4*size <= seed.size <= 1.5*size or seed.area < .1*w*h):
                return None
            seeds.append(seed)
        # A single confirmed foreground is insufficient evidence of traffic.
        # Avoid replacing a good single object lock because spectators moved.
        if not any(sum(.35*s.area <= r.area <= 2.8*s.area and
                       math.dist(s.point, r.point) < 12*s.size for r in plausible) >= 3 for s in seeds):
            return None
        return cls(image, boxes, foreground, fps, seeds, plausible, learn_appearance, frame_count)

    def __init__(self, first, boxes, foreground, fps, seeds, regions, learn_appearance=False, frame_count=None):
        self.foreground, self.previous = foreground, regions
        self.cars = [_Car(seed, foreground.road.shape, fps) for seed in seeds]
        self.initial_samples = [HybridTrackSample(0, (x+w/2, y+h/2), (x, y, w, h), "initialized")
                                for x, y, w, h in boxes]
        self.gallery = (IdentityGallery([s.embedding(first, foreground.gain) for s in seeds])
                        if len(seeds) > 1 else None)
        self.t = self.high_matches = self.low_matches = self.reidentified = 0
        self.reid_hits = set()
        # Optional per-recording embedding (see appearance.py), learned while
        # tracking. With it, a car that the motion gates cannot recover may
        # return on appearance alone.
        self.appearance = None
        # Relative frame zero is the seed. A fit on the final frame cannot
        # help a subsequent assignment. Stop collecting after the last fit.
        self.fit_at = [max(2, round(s*fps)) for s in FIT_SECONDS]
        if frame_count is not None:
            self.fit_at = [t for t in self.fit_at if t < frame_count - 1]
        enabled = learn_appearance and len(seeds) > 1
        self.learner = Learner(foreground.road.shape[1]) if enabled and self.fit_at else None
        self.appearance_status = 'off' if not enabled else 'short' if not self.fit_at else 'fallback'
        self.seed_vectors = [s.embedding(first, foreground.gain) for s in seeds] if self.learner else []
        self.revisions = {}
        self.strays = {}
        self.returns = self.merges = self.releases = 0
        self.current = [[] for _ in seeds]
        self.runs = [[] for _ in seeds]
        self.memory = None
        self._recent = [None for _ in seeds]
        # Short, unambiguous chains of all bodies, one per region of this frame.
        self.bodies, self.body_of = [], []
        # Body chains of the last few frames, also those that ended in a
        # contact, and the last positions of each car on them.
        self.recent = []
        self.horizon = max(3, round(.2*fps))
        self.trails = [deque(maxlen=self.horizon) for _ in seeds]
        self.owned = set()

    @property
    def reid_stats(self):
        if not self.gallery:
            return None
        return dict(model="kernel_ridge", views=[len(v) for v in self.gallery.views],
                    reidentified=self.reidentified)

    def _separate(self, regions, image, gain):
        for region in regions:
            # A growing box alone also occurs as the camera perspective
            # changes. Require two nearby bodies in the preceding frame.
            nearby = [c for c in self.cars if c.gap <= 3 and
                      1 < region.area/c.area < 3.2 and .95 < region.size/c.size < 3.1 and
                      math.dist(c.center, region.point) < .73*region.size]
            if not nearby:
                yield region
                continue
            previous = [p for p in self.previous if math.dist(region.point, p.point) < 1.55*region.size]
            # During contact the combined silhouette can shrink as the cars overlap.
            continuing = sum(p.split for p in previous) >= 2
            neighbors = sum(.18*region.area < p.area < .87*region.area for p in previous) >= 2
            growing = [c for c in nearby if region.area > 1.43*c.area]
            if continuing or (neighbors and growing):
                target = min(nearby if continuing else growing, key=lambda c: math.dist(c.center, region.point))
                parts = _split(region, image, gain, target)
                if parts:
                    yield from parts
                    continue
            if neighbors and growing:
                parts = _split(region, image, gain)
                if any(c.cost(part) < 1.35 for part in parts for c in growing):
                    yield from parts
                    continue
            yield region

    def _associate(self, regions, image, gain):
        costs = self._costs(regions)
        views = {}
        if not self.gallery and self.cars[0].occluded:
            return [], views
        if self.gallery:
            # Evaluate the learned classifier for conflicts, returns and
            # occasional clear training views. Never train on a split.
            for j, region in enumerate(regions):
                possible = np.flatnonzero(costs[:, j] < 1.2)
                if region.split or not len(possible):
                    continue
                if len(possible) == 1 and self.t % 3 and self.cars[possible[0]].gap == 1:
                    continue
                vector = region.embedding(image, gain)
                match = self.gallery.compare(vector)
                views[j] = (vector, match)
                for i in possible:
                    car = self.cars[i]
                    if car.occluded and (not match.distinct(i) or match.similarity[i] < .92):
                        costs[i, j] = math.inf
                    # A moving fragment of the right color can hijack a track
                    # after a gap. Require some appearance evidence before it
                    # can reset the position and shrink the expected body size.
                    elif car.gap > 1 and region.area < _CLEAR_AREA_FRACTION*car.area and not match.supports(i):
                        costs[i, j] = math.inf
                if len(possible) > 1 or any(self.cars[i].gap > 1 for i in possible):
                    costs[:, j] -= .16*np.clip(match.margin, -.6, .6)
        self._refuse_other_bodies(costs)
        self._refuse_continuations(costs, regions)
        self._abstain_on_rival_returns(costs, regions)
        self._confirm_returns(costs, regions, image, gain)
        self._resolve_split(costs, regions, image, gain)
        self._doubt_after_split(costs, regions, image, gain)
        # A region that no car can take never changes the assignment: a miss
        # costs less. Drop it so the Hungarian step works on a small matrix.
        usable = np.flatnonzero((costs < _MATCH_LIMIT).any(axis=0))
        return [(i, int(usable[j])) for i, j in _assign(costs[:, usable], _MATCH_LIMIT)], views

    def _costs(self, regions):
        """car.cost() for all pairs. The scale and contrast limits of cost()
        are checked first for all pairs at once. A pair that fails them costs
        infinity in cost() too, so cost() runs only for the other pairs."""
        costs = np.full((len(self.cars), len(regions)), math.inf)
        if not regions:
            return costs
        size, area, contrast = np.array([(r.size, r.area, r.contrast) for r in regions], float).T
        for i, car in enumerate(self.cars):
            s, a, light = size / car.size, area / car.area, contrast / car.contrast
            possible = ((.31 <= s) & (s <= 2.) & (.14 <= a) & (a <= 2.55) & (light <= 2.45)
                        & (contrast >= min(45., .52*car.contrast)))
            for j in np.flatnonzero(possible):
                costs[i, j] = car.cost(regions[j])
        return costs

    def _chain_bodies(self, regions, t, width):
        live = [c for c in self.bodies if c.end == t-1]
        joined, claimed = link_unique(live, regions, t, width)
        by_region = {b: live[a] for a, b in joined.items()}
        self.body_of = [by_region.get(b) or _Chain(t, r) for b, r in enumerate(regions)]
        self.bodies = self.body_of
        self.recent = [c for c in dict.fromkeys(self.recent + self.body_of) if t - c.end <= self.horizon]
        self.owned.intersection_update(self.recent)

    def _others(self, i, near, radius):
        """Recent body chains that were a separate body beside car i in the
        frames in which the car was seen. Only chains that end within radius
        of the point near are checked."""
        car, trail = self.cars[i], self.trails[i]
        # Selected cars are kept apart by the assignment. Their turns at a
        # hairpin do not follow a straight prediction, so leave out every
        # recent chain that a selected car was on.
        others = []
        for chain in self.recent:
            # A chain of one or two frames has no reliable motion yet.
            if chain in self.owned or len(chain.path) < 3 or math.dist(chain.last, near) > radius:
                continue
            apart = False
            for t, point in trail:
                k = t - chain.start
                if not 0 <= k < len(chain.path):
                    continue
                distance = math.dist(chain.path[k], point)
                if distance < .35*car.size:
                    break           # the same body as the car at that time
                apart |= distance > .7*car.size
            else:
                if apart:
                    others.append(chain)
        return others

    @staticmethod
    def _continues(chain, point, t, rival=None):
        """True if point is where the body of chain is expected at frame t,
        and nearer to that than to the rival position, if one is given."""
        dt = t - chain.end
        guess = (chain.last[0] + chain.velocity[0]*dt, chain.last[1] + chain.velocity[1]*dt)
        distance = math.dist(guess, point)
        return distance < max(4., .4*chain.size) and (rival is None or distance < math.dist(rival, point))

    def _refuse_continuations(self, costs, regions):
        """Motion continuity. A body that was beside the car as a separate
        body keeps its own motion through a contact. A region where that body
        is expected, and nearer to it than to the car, is that body. This
        holds when the car turns over and its paint no longer identifies it."""
        for i, car in enumerate(self.cars):
            candidates = np.flatnonzero(np.isfinite(costs[i]))
            if not len(candidates) or not self.trails[i]:
                continue
            others = self._others(i, car.center, 4*car.size + car.gate)
            for j in candidates:
                region = regions[j]
                if any(self.body_of[j] is o or self._continues(o, region.point, self.t, car.center)
                       for o in others):
                    # At a corner the two cars may form one silhouette that
                    # continued the other chain. Keep the shared measurement
                    # only if it also covers this moving car's prediction.
                    x, y, w, h = region.box
                    if (car.streak >= 3 and math.hypot(*car.velocity) > .25*car.size
                            and x <= car.center[0] < x+w and y <= car.center[1] < y+h
                            and self._is_merge(car, region, regions)):
                        continue
                    costs[i, j] = math.inf

    @staticmethod
    def _other_body(car, body):
        k = car.last_t - body.start
        return 0 <= k < len(body.path) and math.dist(body.path[k], car.last) > .7*car.size

    def _refuse_other_bodies(self, costs):
        """A missing car cannot continue on a body that was already a
        separate body when the car was last seen. That body is another car,
        for example a car with the same paint that passes a car that turns
        over. A car that comes back from behind something starts a new chain."""
        for i, car in enumerate(self.cars):
            if car.gap < 2:
                continue
            for j in np.flatnonzero(np.isfinite(costs[i])):
                if self._other_body(car, self.body_of[j]):
                    costs[i, j] = math.inf

    def _confirm_returns(self, costs, regions, image, gain):
        """With a learned appearance model, a return after a gap must also
        look most like this car. The describe() gallery alone confuses small,
        distant cars of similar colour."""
        if self.appearance is None or self.memory is None:
            return
        scores = {}
        for i, car in enumerate(self.cars):
            if car.gap <= 1 or not (car.occluded or car.returning):
                continue
            for j in np.flatnonzero(np.isfinite(costs[i])):
                if j not in scores:
                    e = self.appearance(regions[j].embedding(image, gain))
                    scores[j] = [self._similarity(k, e) for k in range(len(self.cars))]
                score = scores[j]
                if score[i] < .6 or int(np.argmax(score)) != i:
                    costs[i, j] = math.inf

    def _resolve_split(self, costs, regions, image, gain):
        """After two bodies merged, take one of the parts only on clear evidence.

        Evidence is the colour from before the merge or, when available,
        the learned appearance. Without it, take neither part. If the car
        stays undecided for several frames, release it: the appearance
        channel can return it later from a confirmed tracklet.
        """
        for i, car in enumerate(self.cars):
            if car.blocked_until >= self.t:
                costs[i] = math.inf
                continue
            if car.merged is None:
                continue
            if self.t - car.merged > 1.5*car.fps and car.gap == 1:
                car.merged = None       # one body for a long time: accept it
                continue
            near = [j for j in np.flatnonzero(costs[i] < 3.) if not regions[j].split]
            if len(near) < 2:
                continue
            colour = {j: math.dist(regions[j].paint, car.anchor) for j in near}
            by_colour = sorted(near, key=colour.get)
            colour_pick = (by_colour[0] if colour[by_colour[1]] - colour[by_colour[0]]
                           > 3. + .15*math.hypot(*car.anchor) else None)
            pick = colour_pick
            if self.appearance is not None and self.memory is not None:
                look = {j: self._similarity(i, self.appearance(regions[j].embedding(image, gain))) for j in near}
                by_look = sorted(near, key=look.get, reverse=True)
                look_pick = by_look[0] if look[by_look[0]] >= .75 and look[by_look[0]] - look[by_look[1]] >= .1 else None
                if look_pick is not None:
                    pick = look_pick if colour_pick in (None, look_pick) else None
                elif colour_pick is not None and look[colour_pick] < look[by_look[0]] - .05:
                    pick = None         # colour and appearance disagree
            if pick is not None:
                for j in near:
                    if j != pick:
                        costs[i, j] = math.inf
                car.merged, car.undecided = None, 0
                continue
            costs[i, near] = math.inf
            car.undecided += 1
            if car.undecided >= 6:
                self.releases += 1
                car.merged, car.undecided = None, 0
                car.blocked_until = self.t + round(car.fps)

    def _is_merge(self, car, region, regions):
        """A larger silhouette has replaced two neighbouring bodies."""
        if car.merged is not None or car.gap != 1:
            return False
        if region.area < 1.25*car.area and region.size < 1.15*car.size:
            return False
        around = lambda found: sum(math.dist(r.point, car.last) < 2.2*car.size for r in found)
        if around(regions) >= around(self.previous):
            return False
        for p in self.previous:
            d = math.dist(p.point, car.last)
            if d < .5*car.size or d > 1.6*car.size or p.size < .6*car.size or p.contrast < 45:
                continue
            nearest = min(regions, key=lambda r: math.dist(r.point, p.point))
            if nearest is region and math.dist(region.point, p.point) < 1.2*region.size:
                return True
        return False

    def _doubt_after_split(self, costs, regions, image, gain):
        """Release a car that follows the wrong body after two bodies part.

        While two cars touch, the merged colour is learned slowly. When they
        part, motion picks the nearer body. If for several frames another
        body in reach matches the colour from before the merge clearly
        better, stop following the nearer one. A gap is safer than a swap.
        With a learned appearance model, a clearly better match to the car's
        memory counts as the same evidence.
        """
        embedded = {}
        for i, car in enumerate(self.cars):
            # Only a body within the assignment gate can compete for this ID.
            reach = np.flatnonzero(costs[i] < _MATCH_LIMIT)
            if car.gap != 1 or len(reach) < 2:
                car.doubt = max(0, car.doubt-1)
                car.evidence *= .7
                continue
            nearest = reach[np.argmin(costs[i, reach])]
            colour = {j: math.dist(regions[j].paint, car.anchor) for j in reach}
            best = min(colour, key=colour.get)
            worse = best != nearest and colour[nearest] - colour[best] > 3. + .15*math.hypot(*car.anchor)
            if worse:
                car.doubt += 1
            else:
                car.doubt = max(0, car.doubt-1)
            # Appearance: compare only with bodies next to the followed one.
            # The evidence decays, so a few clear frames are enough and noise
            # in single frames is not.
            near = [j for j in reach if not regions[j].split and regions[j].size >= .5*car.size]
            if self.appearance is not None and nearest in near and len(near) > 1:
                for j in near:
                    if j not in embedded:
                        embedded[j] = self.appearance(regions[j].embedding(image, gain))
                look = {j: self._similarity(i, embedded[j]) for j in near}
                other = max((j for j in near if j != nearest), key=look.get)
                gain_ = look[other] - look[nearest] if look[other] >= .75 else 0.
                car.evidence = .7*car.evidence + max(0., gain_)
            else:
                car.evidence *= .7
            if car.doubt >= 3 or car.evidence > .5:
                costs[i, nearest] = math.inf
                car.paint = car.anchor

    def _abstain_on_rival_returns(self, costs, regions):
        """A car returning from an occlusion or the image edge may not take a
        body that another missing selection explains about as well.

        Two missing cars of similar paint can both reappear anywhere. Without
        a motion prior, the identity model alone is not enough to tell which
        one this is. Leave both cars missing rather than risk a swap.
        """
        missing = [i for i, car in enumerate(self.cars) if car.gap > 1]
        if len(missing) < 2:
            return
        for j, region in enumerate(regions):
            for i in missing:
                car = self.cars[i]
                if not (car.occluded or car.returning) or not math.isfinite(costs[i, j]):
                    continue
                own = math.dist(region.paint, car.paint)
                mine = car.presence(region.point)
                for k in missing:
                    rival = self.cars[k]
                    if k == i or math.dist(region.paint, rival.paint) > own + 6. + .15*own:
                        continue
                    # A car missing for a long time could be anywhere on the
                    # course, so it is a weak explanation of this position. Keep
                    # the return only if it is clearly more likely for this car.
                    if rival.presence(region.point) * 4. > mine:
                        costs[i, j] = math.inf
                        break

    def update(self, image, t, *, allowed=None, prepared=None):
        if t <= self.t:
            raise ValueError("Frame indices must increase.")
        self.t = t
        self.reid_hits.clear()
        for car in self.cars:
            car.project(t)
        regions = self.foreground.extract(image, prepared)
        gain = self.foreground.gain
        regions = [r for r in self._separate(regions, image, gain) if not allowed or allowed(r.point)]
        self._chain_bodies(regions, t, image.shape[1])
        pairs, views = self._associate(regions, image, gain)
        output = [None] * len(self.cars)
        for i, j in pairs:
            car, region = self.cars[i], regions[j]
            if self._is_merge(car, region, regions):
                car.merged = t
                self.merges += 1
            isolated = all(r is region or math.dist(r.point, region.point) > 2.5*car.size for r in regions)
            output[i] = car.accept(t, region, isolated)
            if output[i] is None:
                continue
            self.trails[i].append((t, region.point))
            self.owned.add(self.body_of[j])
            if region.split:
                self.low_matches += 1
            else:
                self.high_matches += 1
            if j in views:
                vector, match = views[j]
                if (car.returning or car.occluded) and match.distinct(i):
                    self.reidentified += 1
                    self.reid_hits.add(i)
                if (car.streak >= 3 and t % 3 == 0 and .55 <= region.area/car.area <= 1.8
                        and all(r is region or math.dist(r.point, region.point) > 1.6*car.size
                                for r in regions)):
                    self.gallery.learn(i, vector, match)
        self.previous = regions
        if self.learner is not None or self.appearance is not None:
            self._remember(output, pairs, regions, image, gain, t)
        if self.learner is not None:
            self._learn(regions, image, gain, t)
        if self.appearance is not None:
            self._reacquire(output, pairs, regions, image, gain, t)
        return [row or car.miss(t) for car, row in zip(self.cars, output)]

    # Appearance memory and returns -------------------------------------------------

    def _learn(self, regions, image, gain, t):
        self.learner.observe(t, regions, image, gain, self.body_of)
        if t not in self.fit_at:
            return
        head = self.learner.fit()
        if t == self.fit_at[-1]:
            self.learner = None
        if head is not None:
            # A refit changes the space. Embed the stored views again.
            self.appearance = head
            self.appearance_status = 'active'
            self._recent = [None for _ in self.cars]
            self.memory = [self._embed_runs(i) for i in range(len(self.cars))]

    def _unit_mean(self, vectors):
        return mean_unit(self.appearance(np.asarray(vectors)))

    def _embed_runs(self, i):
        return [self.appearance(self.seed_vectors[i])] + [self._unit_mean(r) for r in self.runs[i]]

    def _remember(self, output, pairs, regions, image, gain, t):
        """Keep the describe() vectors of clear, isolated views, one list per continuous run."""
        for i, j in pairs:
            car, region, row = self.cars[i], regions[j], output[i]
            if (row is None or car.merged is not None or car.streak < 3 or t % 3 or region.split
                    or not .55 <= region.area/car.area <= 1.8
                    or any(r is not region and math.dist(r.point, region.point) <= 2.5*car.size
                           for r in regions)):
                continue
            vector = region.embedding(image, gain)
            # Never learn a view that the model says is another car.
            if self.appearance is not None and self.memory is not None:
                e = self.appearance(vector)
                if max(float(v @ e) for v in self.memory[i]) < .6:
                    continue
            run = self.current[i]
            run.append(vector)
            self._recent[i] = None
            if len(run) > 128:
                # Thin older views but retain recent views at full resolution.
                del run[:96:2]
        for i, row in enumerate(output):
            if row is None and self.current[i]:
                self.runs[i] = (self.runs[i] + [self.current[i]])[-_MAX_RUNS:]
                if self.appearance is not None:
                    # The seed and completed runs stay in the same embedding space until refit.
                    memory = self.memory[i]
                    memory.append(self._unit_mean(self.current[i]))
                    if len(memory) > _MAX_RUNS + 1:
                        del memory[1]
                self.current[i] = []
                self._recent[i] = None

    def _similarity(self, i, e):
        views = list(self.memory[i])
        if self.current[i]:
            if self._recent[i] is None:
                self._recent[i] = self._unit_mean(self.current[i][-12:])
            views.append(self._recent[i])
        return max(float(v @ e) for v in views)

    @classmethod
    def _can_return(cls, car, body, chain, paint):
        """Time, paint, size and reach checks of a return on appearance."""
        gap = chain.start - car.last_t
        return not (gap < 1 or chain.start <= car.blocked_until or cls._other_body(car, body)
                    or math.dist(paint, car.anchor) > 10. + .5*math.hypot(*car.anchor)
                    or not .5 <= chain.size/car.size <= 2.
                    or math.dist(car.last, chain.path[0]) > 2*car.size + 1.5*car.size*car.stride*gap)

    def _stray_is_other(self, i, chain):
        """A stray that starts where another recent body was expected is that body."""
        return any(self._continues(o, chain.path[0], chain.start)
                   for o in self._others(i, chain.path[0], 4*self.cars[i].size + 8*self.cars[i].stride*self.horizon))

    def _reacquire(self, output, pairs, regions, image, gain, t, *, views=4, floor=.75, margin=.10):
        """Return a missing car on a new body that clearly looks like it.

        Free bodies are joined into short unambiguous chains. After several
        views, a chain joins the missing car whose memory it matches, if the
        match is above the floor and clearly better than for every other
        selection, tracked or missing. A chain that started while the car was
        still observed is another car. Paint and size must also agree.
        """
        missing = [i for i, row in enumerate(output)
                   if row is None and t > self.cars[i].blocked_until and t - self.cars[i].last_t >= 2]
        if not missing:
            self.strays = {}
            return
        taken = {j for i, j in pairs if output[i] is not None}
        sizes = [self.cars[i].size for i in missing]
        lo, hi = .4*min(sizes), 2.5*max(sizes)
        # A stray is the part of a body chain in which the body is free. The
        # body chains of this frame give the links: no second linking pass.
        strays = {}
        for j, region in enumerate(regions):
            # A return must end on a valid measurement of this frame.
            # A stale view would assign an earlier location to the current frame.
            if j in taken or region.split or region.contrast < 45 or not lo <= region.size <= hi:
                continue
            body = self.body_of[j]
            stray = self.strays.get(body) if body.start < t else None
            if stray is None:
                strays[body] = _Chain(t, region)
                continue
            stray.end, stray.velocity, stray.size, stray.area = t, body.velocity, body.size, body.area
            # Keep the origin for reach checks, plus only the views used for
            # scoring. Never backfill a long gap from a handful of late views.
            stray.path.append(region.point)
            x, y, w, h = region.box
            crop = None if region.vector is not None else (image[y:y+h, x:x+w].copy(), gain[y:y+h, x:x+w] > 20)
            stray.views.append((t, region, crop))
            if len(stray.views) > 8:
                del stray.views[0], stray.path[1]
            strays[body] = stray
        self.strays = strays
        for body, chain in list(strays.items()):
            if len(chain.views) < views or max(math.dist(chain.path[0], p) for p in chain.path) < chain.size:
                continue
            paint = np.median([v[1].paint for v in chain.views], axis=0)
            eligible = {i for i in missing if self._can_return(self.cars[i], body, chain, paint)
                        and not self._stray_is_other(i, chain)}
            if not eligible:
                continue
            for _, region, crop in chain.views:
                if region.vector is None:
                    region.vector = describe(*crop)
            e = self._unit_mean([r.vector for _, r, _ in chain.views])
            score = np.array([self._similarity(i, e) for i in range(len(self.cars))])
            order = np.argsort(score)[::-1]
            best = int(order[0])
            second = float(score[order[1]]) if len(order) > 1 else -1.
            if best not in eligible or score[best] < floor or score[best] - second < margin:
                continue
            car = self.cars[best]
            region = chain.views[-1][1]
            self.trails[best].extend((vt, r.point) for vt, r, _ in chain.views)
            self.owned.add(body)
            self.revisions[best] = [HybridTrackSample(vt, r.point, r.box, "reacquired")
                                    for vt, r, _ in chain.views[:-1]]
            car.last, car.last_t, car.box = region.point, t, region.box
            car.velocity, car.size, car.area = chain.velocity, chain.size, chain.area
            car.merged, car.undecided = None, 0
            car.paint, car.streak, car.pending, car.doubt, car.evidence = car.anchor, 0, None, 0, 0.
            output[best] = HybridTrackSample(t, region.point, region.box, "reacquired")
            self.reidentified += 1
            self.returns += 1
            self.reid_hits.add(best)
            del self.strays[body]
            missing.remove(best)
            if not missing:
                break
