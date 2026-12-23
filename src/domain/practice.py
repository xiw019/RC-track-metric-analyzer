"""Attendance rules in capture seconds and preview coordinates."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import chain, combinations, islice, pairwise
from math import dist, hypot
from statistics import median
from typing import Collection, Iterable

from .crossing import FinishLine, passage
from .livery import (AppearanceMemory, ReturnConfidence, body_match, livery_match,
                     local_body_match, matches_route_view, near_route, neutral_tone,
                     paired_body_match, profile, separate_neighbour)

PREDICTION_HORIZON = .12
MAX_PASSAGE_STEP = 380.
CONFIRM = 1.
REJOIN = 2.
ROUTE_GRACE = .15
ABSENCE = 20.
MAX_CARS = 12
ROUTE_SAMPLES = 12


def detection_order(box, contour_area):
    """Prioritise measured foreground, then break ties by position and size."""
    x, y, w, h = box
    if contour_area is None:
        # Other detectors supply only a box. Use raster order for equal areas.
        return -w * h, 1, y, x, w, h
    # Keep the native detector's bottom-to-top priority for equal contours.
    return -contour_area, 0, -y, -x, w, h


@dataclass(frozen=True)
class Observation:
    box: tuple[float, float, float, float]
    palette: tuple[float, ...] = ()
    chroma: tuple[float, float] | None = None
    markings: tuple[float, float] | None = None
    contour_area: float | None = None

    def priority(self):
        return detection_order(self.box, self.contour_area), self.palette, self.chroma or (), self.markings or ()

    @property
    def center(self):
        x, y, w, h = self.box
        return x + w / 2, y + h / 2

    @property
    def size(self):
        return hypot(*self.box[2:])


@dataclass
class Track:
    key: int
    first: float
    seen: float
    observation: Observation
    origin: tuple[float, float]
    velocity: tuple[float, float] = (0., 0.)
    hits: int = 1
    confirmed: bool = False
    uncertain: bool = False
    signature: tuple[float, ...] = ()
    paint: int | None = None
    confidence: ReturnConfidence | None = field(default=None, init=False, repr=False)
    partner: int | None = field(default=None, init=False, repr=False)
    body_confidence: ReturnConfidence | None = field(default=None, init=False, repr=False)
    body_candidates: frozenset[int] = field(default_factory=frozenset, init=False, repr=False)
    shared_with: int | None = field(default=None, init=False, repr=False)
    initial: Observation = field(init=False)
    trail: deque = field(default_factory=lambda: deque(maxlen=360), repr=False)
    _motion: deque = field(default_factory=lambda: deque(maxlen=180), init=False, repr=False)
    _visible: tuple[Observation, ...] = field(default=(), init=False, repr=False)
    _pigment: tuple[int | None, float] | None = field(default=None, init=False, repr=False)
    _tone: tuple[float, float] | None = field(default=None, init=False, repr=False)

    @property
    def tone(self) -> tuple[float, float] | None:
        if self._tone is None and self.observation.chroma is not None and len(self.trail) >= 7:
            colours = [o.chroma for _, o in self.trail if o.chroma is not None]
            if len(colours) >= 7:
                red, blue = zip(*colours)
                self._tone = (sum(red) / len(red), sum(blue) / len(blue))
        return self._tone

    def __post_init__(self):
        self.initial = self.observation
        self.trail.append((self.first, self.initial))

    @property
    def pigment(self) -> tuple[int | None, float]:
        if self._pigment is None:
            patches = [o.palette[:8] for _, o in self.trail if len(o.palette) >= 8]
            if len(patches) < 7:
                return None, 0.
            amounts = [sum(values) / len(patches) for values in zip(*patches)]
            self._pigment = (amounts.index(max(amounts)), max(amounts))
        return self._pigment

    def follows_neighbor(self, candidate, expected=None):
        """A smaller dark object can be visible even when split-box suppression hid its track."""
        body = self.observation
        if not self.confirmed or len(self._visible) < 2 or not body.markings or not candidate.markings:
            return False
        size = body.size
        if candidate.size >= .7 * size or body.markings[1] - candidate.markings[1] < .15:
            return False
        # A partially hidden car may still lie inside its predicted body. A
        # circular gate would also admit a neighbor just beyond its narrow side.
        if expected is not None:
            x, y = candidate.center
            if abs(x - expected[0]) <= body.box[2] / 2 and abs(y - expected[1]) <= body.box[3] / 2:
                return False
        travel = dist(body.center, candidate.center)
        return any(other.markings and other.size < .7 * size
                   and body.markings[1] - other.markings[1] >= .15
                   and .7 * size < dist(body.center, other.center) < 2 * size
                   and dist(other.center, candidate.center) < travel for other in self._visible)

    def _search_size(self, at: float, candidate: Observation) -> float:
        """A briefly clipped tail can make the next front fragment seem too far away."""
        old = self.observation
        age = at - self.seen
        if self.confirmed or age > .05 or len(self.trail) < 4 or not candidate.chroma:
            return old.size
        recent = [(t, obs) for t, obs in islice(reversed(self.trail), 4)
                  if self.seen - .4 <= t < self.seen and obs.chroma]
        if len(recent) < 3:
            return old.size
        size = median(obs.size for _, obs in recent)
        if old.size >= .7 * size or not .35 * size < candidate.size < 1.5 * size:
            return old.size
        dx, dy = (b - a for a, b in zip(old.center, candidate.center))
        vx, vy = self.velocity
        if dx * vx + dy * vy <= .9 * hypot(vx, vy) * hypot(dx, dy):
            return old.size
        # Compare speed over the whole approach, not just two partial boxes.
        start, anchor = recent[-1]
        prior = dist(anchor.center, old.center) / (self.seen - start)
        speed = dist(anchor.center, candidate.center) / (at - start)
        if prior * age <= 3 or not .75 * speed < prior < 1.5 * speed:
            return old.size
        same_paint = (self.paint is not None and self.paint < len(candidate.palette)
                      and candidate.palette[self.paint] >= .25)
        tone = profile(obs.chroma for _, obs in recent)
        return size if same_paint or dist(tone, candidate.chroma) <= .10 else old.size

    def _wrong_neutral_car(self, candidate, score):
        """Check the body history before following a white car out of traffic."""
        if not self.confirmed or not neutral_tone(candidate.chroma):
            return False
        old = self.observation
        # A merged box can split with only the unpainted car visible.
        paint = self.paint
        if (candidate.size < .7 * old.size and paint is not None
                and paint < min(len(self.signature), len(old.palette))
                and self.signature[paint] > .65 and old.palette[paint] > .25 and _strong_history(self)):
            return True
        # An edge fragment may have lost its tint, but the body was dark.
        return (score > 1.5 and len(self.signature) == 11 and self.signature[10] >= .55
                and old.markings is not None and candidate.markings is not None
                and candidate.markings[1] - old.markings[1] > .15
                and dist(old.center, candidate.center) > 2 * old.size)

    def score(self, at, candidate):
        age = at - self.seen
        old = self.observation
        if self.uncertain or age > REJOIN or not .26 < candidate.size / old.size < 3.8:
            return None
        expected = tuple(x + v * min(age, PREDICTION_HORIZON) for x, v in zip(old.center, self.velocity))
        error = dist(expected, candidate.center)
        evidence = candidate.palette[:8]
        pigment = max(evidence, default=0)
        hue = evidence.index(pigment) if pigment > .16 else None
        distinct = self.paint is not None and self.paint == hue
        if self.paint is not None and hue is not None and self.paint != hue and pigment > .25:
            return None
        # Beyond the prediction horizon, a car on the adjacent lane can
        # enter the search radius while travelling in the opposite direction.
        if age > PREDICTION_HORIZON and self.confirmed and candidate.chroma:
            prior = self.tone
            # A dark fragment after a split cannot stand in for a pale shell.
            if (candidate.size < .5 * old.size and len(candidate.palette) == len(self.signature) == 11
                    and candidate.palette[10] - self.signature[10] > .5):
                return None
            # A small, differently tinted fragment cannot restart a stale track.
            if age > CONFIRM and candidate.size < .65 * old.size and prior and dist(prior, candidate.chroma) > .14:
                return None
            faded_nearby = error <= 2 * old.size and neutral_tone(candidate.chroma)
            if (prior and hypot(*prior) >= .14 and not faded_nearby
                    and dist(prior, candidate.chroma) > .18 and tone_distance(prior, candidate.chroma) > .12):
                return None
        # Avoid letting a stale prediction claim a distant car on colour alone.
        if (age > .4 and self.confirmed and self.pigment[1] > .1
                and (not distinct or error > max(32., old.size * 1.5))):
            return None
        size = self._search_size(at, candidate)
        limit = min(160., max(18., size * .8) + age * (550 if self.hits > 1 else 1500))
        if error > limit and not (distinct and error < min(200, 30 + 1300 * age)):
            return None
        if self.follows_neighbor(candidate, expected):
            return None
        color = sum(abs(a - b) for a, b in zip(old.palette, candidate.palette)) / 2
        if not distinct and (color > .95 or (age > .25 and color > .55)):
            return None
        paint = sum(abs(a - b) for a, b in zip(self.signature[:8], candidate.palette[:8]))
        base = error / limit + color * .24 + paint * .52 + min(age * 4, 1) * .75
        if distinct:
            base = base * .55 - .25
        if self._wrong_neutral_car(candidate, base):
            return None
        return base + (.6 if not self.confirmed else 0)

    def update(self, at, candidate, visible=(), *, shared_with=None):
        self._visible = visible
        dt = at - self.seen
        self.velocity = tuple(.7 * (b - a) / dt + .3 * v for a, b, v in zip(
            self.observation.center, candidate.center, self.velocity))
        self.seen, self.observation = at, candidate
        self.shared_with = shared_with
        if shared_with is not None:
            # A merged centre can guide motion but cannot confirm a new car or teach its appearance.
            return
        self.signature = tuple(.9 * a + .1 * b for a, b in zip(
            self.signature or candidate.palette, candidate.palette))
        if self.paint is not None and (not self.signature or self.signature[self.paint] < .04):
            self.paint = None
        if self.paint is None and self.hits > 6 and max(self.signature[:8], default=0) > .21:
            self.paint = self.signature.index(max(self.signature[:8]))
        if at - self.trail[-1][0] >= .075:
            self.trail.append((at, candidate))
            self._pigment = None
            self._tone = None
        self.hits += 1
        if not self.confirmed:
            self._confirm_motion()

    def stationary_patch(self) -> bool:
        """Require a full second of weak colour confined to the initial box diagonal."""
        if self.confirmed or self.uncertain or self.seen - self.first < CONFIRM:
            return False
        if not self._motion or self.hits > self._motion.maxlen + 1:
            return False
        # The motion buffer includes measurements between appearance samples.
        return (self.tone is not None and hypot(*self.tone) < .10
                and all(dist(self.origin, point) <= self.initial.size for point in self._motion))

    def _confirm_motion(self):
        # A car can cross and stop between samples of the appearance trail.
        point = self.observation.center
        if not self._motion or self._motion[-1] != point:
            self._motion.append(point)
        if self.seen - self.first < CONFIRM or self.hits < 6:
            return
        # A shrinking obstruction can move its centre within its original box.
        span = max(18., self.initial.size, self.observation.size)
        moved = dist(self.origin, point)
        if moved <= span:
            return
        # Ignore jumps between two stationary detections. A wide turn can
        # leave both endpoints behind, but one distant outlier cannot prove it.
        margin = min(span, moved / 3)
        wide = False
        for sample in self._motion:
            a, b = dist(self.origin, sample), dist(point, sample)
            if min(a, b) <= margin:
                continue
            if max(a, b) <= moved or wide:
                self.confirmed = True
                self._motion.clear()
                return
            wide = True


def follows_route(previous: Track, incoming: Track, *, geometry_only=False) -> bool:
    """Compare a moving sequence against prior travel in the same direction."""
    if not incoming.confirmed or len(incoming.trail) < 7 or len(previous.trail) < 30:
        return False
    samples = list(incoming.trail)[-ROUTE_SAMPLES:]
    if max(dist(samples[0][1].center, obs.center) for _, obs in samples) < 60:
        return False
    prior = list(previous.trail)
    for index, (start, anchor) in enumerate(prior):
        if dist(anchor.center, samples[0][1].center) > 90:
            continue
        hits = 0
        direction = 0.
        last = index - 1
        last_point = None
        for t, observation in samples:
            elapsed = t - samples[0][0]
            # Keep correspondences ordered and tolerate small pace changes.
            for n in range(last + 1, min(len(prior), index + 18)):
                old_at, old = prior[n]
                delta = old_at - start - elapsed
                if delta > .24:
                    break
                if delta < -.24 or not near_route(old, observation):
                    continue
                if not .55 <= observation.size / old.size <= 1.8:
                    continue
                if not geometry_only:
                    if not observation.palette or len(observation.palette) != len(old.palette):
                        continue
                    if sum(abs(a - b) for a, b in zip(observation.palette, old.palette)) > .65:
                        continue
                if last_point is not None:
                    direction += sum((x - a) * (y - b) for x, a, y, b in zip(
                        observation.center, last_point, old.center, prior[last][1].center))
                last_point = observation.center
                hits += 1
                last = n
                break
        if hits >= .7 * len(samples) and direction > 0:
            return True
    return False


def distinctive_body(previous: Track, incoming: Track) -> bool:
    """Require recurring coloured features across views before searching a pack."""
    old, strength = previous.pigment
    new, amount = incoming.pigment
    if old is None or old != new or strength <= .1 or abs(strength - amount) >= .25:
        return False
    # Reflections can wash out a coloured patch. Require repeated sightings
    # rather than trusting one strong frame in the new sequence.
    return sum(len(o.palette) >= 8 and o.palette[old] > .12 for _, o in incoming.trail) >= 3


def tone_distance(prior: tuple[float, float], sample: tuple[float, float]) -> float:
    """Allow the same paint to lose saturation in a distant view."""
    ratio = max(.4, min(1.25, hypot(*sample) / max(.01, hypot(*prior))))
    return dist((prior[0] * ratio, prior[1] * ratio), sample)


def _strong_history(track: Track) -> bool:
    return len(track.trail) >= 30 and track.tone is not None and hypot(*track.tone) >= .14


def supports_return(previous: Track, incoming: Track, others: dict[int, Track]) -> bool:
    """Check sustained body colour against motion on a previously observed lane."""
    if not _strong_history(previous):
        return False
    prior, current = previous.tone, incoming.tone
    if not current or neutral_tone(current):
        return False
    if tone_distance(prior, current) > .065:
        return False
    # An average can resemble the missing car after two rivals cross.
    samples = list(incoming.trail)[-ROUTE_SAMPLES:]
    matches = sum(o.chroma is not None and hypot(*o.chroma) >= .06
                  and tone_distance(prior, o.chroma) < .09 for _, o in samples)
    if matches < .6 * len(samples):
        return False
    # A car can disappear before completing a lap. Other cars provide
    # evidence of the lane and direction, never of this car's identity.
    return any(not car.uncertain and follows_route(car, incoming, geometry_only=True)
               for car in others.values())


def possible_return(previous: Track, incoming: Track, *, crowded: bool,
                    field_tracks: dict[int, Track]) -> bool:
    """Compare the beginning of a new observation track with the last known box."""
    gap = incoming.first - previous.seen
    if not 0 < gap < ABSENCE:
        return False
    if previous.paint is not None and incoming.paint is not None and previous.paint != incoming.paint:
        return False
    if gap > REJOIN and incoming.confirmed and not previous.uncertain:
        if (not crowded or distinctive_body(previous, incoming)) and follows_route(previous, incoming):
            return True
        if crowded and supports_return(previous, incoming, field_tracks):
            return True
    before, after = previous.observation, incoming.initial
    if not .65 <= after.size / before.size <= 1.55:
        return False
    # A car can be well away from the point of reappearance by confirmation.
    radius = (2.5 if crowded else 5) * max(before.size, after.size)
    if dist(before.center, after.center) > min(160., max(25., radius)):
        return False
    if gap <= REJOIN and previous.follows_neighbor(after):
        return False
    left = previous.signature or before.palette
    right = incoming.signature or after.palette
    if not left or len(left) != len(right):
        return False
    if crowded and _shared_loss(previous, incoming.first, field_tracks.values()):
        return False
    return sum(abs(a - b) for a, b in zip(left, right)) / 2 <= (.2 if crowded else .32)


def conflicting_tone(prior: Track, incoming: Track, rivals: Iterable[Track]) -> bool:
    """Reject competing paint evidence even when the location looks plausible."""
    old, new = prior.tone, incoming.tone
    if not old or not new or hypot(*old) < .14:
        return False
    if not neutral_tone(new) and tone_distance(old, new) > .14:
        return True
    return any(other is not prior and other is not incoming and other.tone is not None
               and (dist(other.tone, old) < .08 or dist(other.tone, new) < .055)
               for other in rivals)


def _seen_apart(left: Track, right: Track) -> bool:
    """Require repeated simultaneous sightings in separate locations."""
    other = iter(right.trail)
    sample = next(other, None)
    hits = 0
    for at, obs in left.trail:
        while sample and sample[0] < at - .05:
            sample = next(other, None)
        if not sample:
            break
        when, rival = sample
        if when <= at + .05 and dist(obs.center, rival.center) > 2 * max(obs.size, rival.size):
            hits += 1
            if hits >= 5:
                return True
            sample = next(other, None)
    return False


def _short_loss(track: Track, at: float, reviewed: frozenset[int]) -> bool:
    if not CONFIRM < at - track.seen <= REJOIN or not track.confirmed or track.uncertain:
        return False
    if track.pigment[1] <= .1:
        return track.key not in reviewed and len(track.trail) >= 30 and track.observation.markings is not None
    return _strong_history(track)


def _loss_hue(track: Track) -> int | None:
    # A weak colour peak cannot distinguish two low-saturation shells.
    hue, strength = track.pigment
    return hue if strength > .1 else None


def _shared_loss(car: Track, at: float, tracks: Iterable[Track], reviewed=frozenset()) -> bool:
    """A stale position cannot identify either of two cars lost together."""
    return _short_loss(car, at, reviewed) and any(
        other is not car and abs(other.seen - car.seen) <= .15 and _short_loss(other, at, reviewed)
        and _loss_hue(other) == _loss_hue(car) and _seen_apart(car, other) for other in tracks)


def _pale_candidates(car: Track, previous: dict[int, Track]) -> frozenset[int]:
    """Remember joint losses even if one car resumes before the other confirms motion."""
    if car.body_candidates or car.pigment[1] >= .25:
        return car.body_candidates
    return frozenset(k for k, p in previous.items() if _loss_hue(p) is None
                     and _shared_loss(p, car.first, previous.values()))


def _needs_livery_check(car: Track, at: float, rivals: tuple[Track, ...]) -> bool:
    """A resumed or disputed rival appeared during the gap. Verify identity before linking."""
    if not rivals or not CONFIRM < at - car.seen < ABSENCE or not car.confirmed or car.pigment[1] <= .1:
        return False
    return any(other.first > car.seen and at - other.seen <= CONFIRM
               and other.pigment[1] > .1 and other.pigment[0] == car.pigment[0] for other in rivals)


def _unseen_lane(old, car, prior, rivals, memories):
    """Other cars can establish a missing stretch, never contradict a recorded pass."""
    # The regular matcher can fall back to the gallery. Require both sources here.
    hue = old.pigment[0]
    if livery_match(car, prior, hue) is not old:
        return False
    if livery_match(car, prior, hue, memories, trusted_only=True) is not old:
        return False
    samples = list(car.trail)[-ROUTE_SAMPLES:]
    if any(near_route(point, obs) for _, obs in samples for _, point in old.trail):
        return False
    witnesses = [track for track in rivals if track.key in memories and track.confirmed
                 and not track.uncertain and follows_route(track, car, geometry_only=True)]
    return any(_seen_apart(a, b) for a, b in combinations(witnesses, 2))


def _pair_matches(prior, arrivals, open_tracks, candidates, memories, *, short=False):
    """Neither car can win by elimination, even when the other is a clear match."""
    hue = prior[0].pigment[0]
    if arrivals[0].seen != arrivals[1].seen or hue is None:
        return {}
    if any(car.uncertain or not car.confirmed or car.pigment[0] != hue
           or car.pigment[1] <= .1 for car in prior + arrivals):
        return {}
    if not _seen_apart(*prior) or not _seen_apart(*arrivals):
        return {}
    group = {car.key for car in prior + arrivals}
    rivals = [car for k, car in chain(open_tracks.items(), candidates.items())
              if k not in group and (car.confirmed or any(dist(car.origin, o.center) > 18 for _, o in car.trail))
              and not (short and car.stationary_patch())]
    if any(car.pigment[0] == hue and car.pigment[1] > .1 for car in rivals):
        return {}
    matches = {}
    missing_route = False
    for car in arrivals:
        old = livery_match(car, prior, hue, memories, short_pair=short)
        if old is None or conflicting_tone(old, car, rivals) or not supports_return(old, car, open_tracks):
            return {}
        if short and not follows_route(old, car):
            if missing_route or not _unseen_lane(old, car, prior, rivals, memories):
                return {}
            missing_route = True
        matches[car.key] = old.key
    return matches if len(set(matches.values())) == 2 else {}


def _paired_returns(options, contenders, open_tracks, candidates, memories):
    links = {}
    for key, choices in options.items():
        if len(choices) != 2:
            continue
        pair = contenders[choices[0]]
        if (len(pair) != 2 or key != pair[0] or contenders[choices[1]] != pair
                or options[pair[1]] != choices):
            continue
        prior = [open_tracks[k] for k in choices]
        arrivals = [candidates[k] for k in pair]
        if min(car.first for car in arrivals) - max(car.seen for car in prior) <= REJOIN:
            continue
        links.update(_pair_matches(prior, arrivals, open_tracks, candidates, memories))
    return links


def _short_pairs(previous, candidates, memories, options, contenders):
    """A simultaneous loss can end far outside both short motion windows."""
    claims = {}
    groups = {}
    eligible = len(candidates) >= 2 and memories is not None and len(memories) >= 2
    for key, car in candidates.items():
        if car.partner is not None:
            claims[key] = None
        if eligible and car.confirmed and car.pigment[1] > .1:
            groups.setdefault(car.pigment[0], []).append(car)
    for hue, pair in groups.items():
        if len(pair) != 2 or max(t.first for t in pair) > min(t.first for t in pair) + .15:
            continue
        prior = [p for p in previous.values() if p.pigment[0] == hue and p.pigment[1] > .1]
        if (len(prior) != 2 or abs(prior[0].seen - prior[1].seen) > .15
                or any(p.key not in memories for p in prior)
                or not all(CONFIRM < car.first - p.seen <= REJOIN < car.seen - p.seen
                           for car in pair for p in prior)):
            continue
        partners = [(pair[0], pair[1]), (pair[1], pair[0])]
        if any(car.partner not in (None, other.key) for car, other in partners):
            continue
        for car, other in partners:
            if car.partner is None:
                car.partner = other.key
                car.confidence = ReturnConfidence()
            claims[car.key] = None
        matches = _pair_matches(prior, pair, previous, candidates, memories, short=True)
        if all((key not in options or options[key] == [old])
               and (old not in contenders or contenders[old] == [key]) for key, old in matches.items()):
            claims.update(matches)
    if not claims:
        return {}
    # A lost partner or disputed match clears both votes. Never fall back to
    # a single-car claim once two candidates have entered joint confirmation.
    ready = {key for key, old in claims.items()
             if candidates[key].confidence.confirm(candidates[key].trail[-1][0], old)}
    return {key: old if key in ready and candidates[key].partner in ready else None
            for key, old in claims.items()}


def _staggered_return(car: Track, previous: dict[int, Track], memories: dict[int, AppearanceMemory],
                     arrivals: dict[int, Track]) -> tuple[bool, int | None]:
    """Recover a single arrival against all plausible liveries in a small group."""
    hue, amount = car.pigment
    if car.uncertain or hue is None or amount <= .1:
        return False, None
    roster = [p for p in previous.values() if p.pigment[0] == hue and p.pigment[1] > .1]
    if len(roster) not in (2, 3):
        return False, None
    trusted = all(not p.uncertain and p.key in memories for p in roster)
    missing = [p for p in roster if CONFIRM < car.first - p.seen < ABSENCE]
    if len(missing) == len(roster) == 2:
        if (not trusted or not all(car.first - p.seen <= REJOIN < car.seen - p.seen for p in roster)
                or not _seen_apart(*roster)):
            return False, None
    elif len(missing) == 1:
        prior = missing[0]
        visible = [p for p in roster if p is not prior]
        # A rival can resume during confirmation. Keep the initial gap bounds
        # but check prediction expiry at the latest sighting.
        if car.seen - prior.seen <= REJOIN or not any(
                p.first > prior.seen and (p.key not in memories or memories[p.key].resumed) for p in visible):
            return False, None
        # A missing gallery or an interrupted sighting keeps the claim in review.
        if (not trusted or any(p.seen != car.seen for p in visible)
                or not all(_seen_apart(a, b) for a, b in combinations([car, *visible], 2))):
            return True, None
    else:
        return False, None
    if any(p is not car and p.pigment[0] == hue and p.pigment[1] > .1
           and (p.confirmed or dist(p.origin, p.observation.center) > 18) for p in arrivals.values()):
        return True, None
    last = len(missing) == 1
    allow_separated = last and len(roster) == 2 and not memories[missing[0].key].resumed
    winner = livery_match(car, roster, hue, memories, trusted_only=last, allow_separated=allow_separated)
    if winner is None or not any(winner is p for p in missing):
        return True, None
    group = {p.key for p in roster}
    others = (p for p in previous.values() if p.key not in group)
    if (conflicting_tone(winner, car, others) or not supports_return(winner, car, previous)
            or (len(missing) == 2 and not follows_route(winner, car))):
        return True, None
    return True, winner.key


def _body_pair(pair, missing, claims):
    """A common lighting shift needs two distinct cars on both sides of the gap."""
    if (len(missing) != 2 or abs(missing[0].seen - missing[1].seen) > .15
            or abs(pair[0].first - pair[1].first) > .15 or pair[0].seen != pair[1].seen
            or not _seen_apart(*pair) or not _seen_apart(*missing)):
        return {}
    joint = paired_body_match(missing, pair)
    return joint if all(claims[k] in (None, old) for k, old in joint.items()) else {}


def _solo_loss(car, roster):
    """A continuously observed rival must be separate both before and after the gap."""
    lost = [p for p in roster if _loss_hue(p) is None and _short_loss(p, car.first, frozenset())]
    if len(lost) != 1:
        return None
    old = lost[0]
    if any(p.confirmed and p.seen == car.seen and p.first <= old.seen and _loss_hue(p) is None
           and p.observation.markings is not None and _seen_apart(old, p) and _seen_apart(car, p)
           for p in roster):
        return old
    return None


def _local_return(car, roster, candidates, missing):
    """Only an uncontested arrival can use the local gallery."""
    if any(other is not car and (other.confirmed or other.hits > 1 or other.seen == car.seen)
           for other in candidates.values()):
        return None
    # Do not rescore an old view against a moving rival on intervening frames.
    confidence = car.body_confidence
    if confidence and confidence.last == car.trail[-1][0]:
        return confidence.winner if confidence.winner in missing else None
    if car.seen != car.trail[-1][0]:
        return None
    winner = local_body_match(car, roster)
    if winner in missing and any(p.key == winner and follows_route(p, car, geometry_only=True) for p in roster):
        return winner
    return None


def _body_claim(car, roster, candidates, review):
    """Keep a solo loss separate from a shared loss or a longer absence."""
    missing = {p.key for p in roster if REJOIN < car.first - p.seen < ABSENCE
               and len(p.trail) >= 12 and p.observation.markings is not None}
    if len(car.body_candidates) > 1 or (missing and not car.body_candidates):
        missing.update(p.key for p in roster if p.key in car.body_candidates and p.seen < car.first)
        winner = body_match(car, roster)
        if winner is None and car.body_candidates:
            winner = _local_return(car, roster, candidates, missing)
        return missing, winner

    if not car.body_candidates and car.key in review:
        return set(), None
    old = _solo_loss(car, roster)
    if old is None or (car.body_candidates and old.key not in car.body_candidates):
        return set(), None
    review.add(car.key)
    # A plausible split without a recorded route needs review but no extra wait.
    if not car.body_candidates and not follows_route(old, car, geometry_only=True):
        return set(), None
    car.body_candidates = frozenset({old.key})
    if any(len(p.trail) < 30 for p in roster) or body_match(car, roster) not in (None, old.key):
        return {old.key}, None
    return {old.key}, _local_return(car, roster, candidates, {old.key})


def _pale_returns(previous, candidates, memories, links, review, options, contenders):
    """Recover low-saturation shells only after repeated, uncontested evidence."""
    roster = [p for p in previous.values() if p.pigment[1] < .25]
    if len(roster) < 2:
        return
    trusted = all(not p.uncertain and p.key in memories for p in roster)
    claims, eligible = {}, {}
    visible_match = False
    for key, car in candidates.items():
        if (key in links or car.uncertain or not car.confirmed or car.pigment[1] >= .25
                or car.confidence is not None):
            continue
        if not trusted or car.observation.markings is None:
            if car.body_confidence:
                car.body_confidence.confirm(car.seen, None)
            continue
        missing, winner = _body_claim(car, roster, candidates, review)
        if not missing:
            if car.body_confidence:
                car.body_confidence.confirm(car.seen, None)
            continue
        eligible[key] = missing
        if winner is not None and winner not in missing:
            visible_match = True
            winner = None
        claims[key] = winner

    joint = {}
    if not visible_match and len(claims) == len(candidates) == 2:
        pair = list(candidates.values())
        shared = set.intersection(*eligible.values())
        missing = [p for p in roster if p.key in shared]
        joint = _body_pair(pair, missing, claims)
        claims.update(joint)
        if pair[0].seen != pair[1].seen:
            claims = dict.fromkeys(claims)

    ready = {}
    for key, winner in claims.items():
        car = candidates[key]
        if (winner is None or winner in links.values() or list(claims.values()).count(winner) > 1
                or any(k != key for k in contenders.get(winner, ()))
                or (key in options and options[key] != [winner])):
            winner = None
        if car.body_confidence is None:
            car.body_confidence = ReturnConfidence()
        if car.body_confidence.confirm(car.trail[-1][0], winner):
            ready[key] = winner
    # Do not remove a lighting reference before its partner earns a third vote.
    if joint and len(ready) != 2:
        ready.clear()
    links.update(ready)
    review.update(claims)
    review.difference_update(ready)


def _long_claim(car, previous, candidates, memories, choices, contenders):
    """Resolve one long-gap arrival against two cars lost together."""
    hue, strength = car.pigment
    if not car.confirmed or car.uncertain or hue is None or strength <= .1:
        return None
    prior = [p for p in previous.values() if p.pigment[0] == hue and p.pigment[1] > .1]
    if len(prior) != 2 or abs(prior[0].seen - prior[1].seen) > .15:
        return None
    keys = {p.key for p in prior}
    if not keys.issuperset(choices) or any(k != car.key for p in keys for k in contenders.get(p, ())):
        return None
    if any(p.uncertain or p.key not in memories or memories[p.key].resumed for p in prior):
        return None
    if car.first - min(p.seen for p in prior) <= REJOIN or not _seen_apart(*prior):
        return None
    # Require three independent comparisons. The other car may still be absent.
    old = livery_match(car, prior, hue)
    if old is None or old.key not in choices or car.first - old.seen <= REJOIN:
        return None
    gallery = livery_match(car, prior, hue, memories, trusted_only=True, allow_separated=True)
    if gallery is not old or body_match(car, prior, require_current=True) != old.key:
        return None
    others = (p for k, p in previous.items() if k not in keys)
    if conflicting_tone(old, car, chain(others, candidates.values())) or not supports_return(old, car, previous):
        return None
    return old.key


def resolve_returns(open_tracks: dict[int, Track], candidates: dict[int, Track], *,
                    memories: dict[int, AppearanceMemory] | None = None):
    """Link only reciprocal unique matches, including rivals still being confirmed."""
    review = set()
    options = {}
    contenders = {}
    crowded = len(open_tracks) > 1 or sum(car.confirmed for car in candidates.values()) > 1
    # A missing gallery cannot clear a rival for a position-only match.
    memories = memories or {}
    disputed = tuple(t for k, t in open_tracks.items() if k not in memories or memories[k].resumed)
    for key, incoming in candidates.items():
        incoming.body_candidates = _pale_candidates(incoming, open_tracks)
        if incoming.body_candidates:
            review.add(key)
            if incoming.body_confidence is None:
                incoming.body_confidence = ReturnConfidence()
            continue
        for old, previous in open_tracks.items():
            if possible_return(previous, incoming, crowded=crowded, field_tracks=open_tracks):
                options.setdefault(key, []).append(old)
                contenders.setdefault(old, []).append(key)
    links = _paired_returns(options, contenders, open_tracks, candidates, memories) if len(options) >= 2 else {}
    paired = _short_pairs(open_tracks, candidates, memories, options, contenders)
    for key, old in paired.items():
        if old is None:
            review.add(key)
        else:
            links[key] = old
    for key, choices in options.items():
        if key in links or key in paired:
            continue
        claim = _long_claim(candidates[key], open_tracks, candidates, memories, choices, contenders)
        if claim is not None:
            links[key] = claim
            continue
        old = choices[0]
        prior = open_tracks[old]
        if (len(choices) != 1 or len(contenders[old]) != 1 or prior.uncertain
                or _needs_livery_check(prior, candidates[key].first, disputed)):
            review.add(key)
            continue
        # A visible rival cannot be a return, but can invalidate the paint evidence.
        if (crowded or len(candidates) > 1) and candidates[key].first - prior.seen > REJOIN:
            if conflicting_tone(prior, candidates[key], chain(open_tracks.values(), candidates.values())):
                review.add(key)
                continue
            hue, strength = prior.pigment
            if hue is not None and strength > .1:
                # A rival may lose its lane evidence for one frame. Its livery
                # still matters while both cars are missing from the field.
                incoming = candidates[key]
                rivals = (car for other, car in open_tracks.items() if other != old
                          and car.pigment[0] == hue and car.pigment[1] > .1)
                if any(abs(car.pigment[1] - strength) < .15 or (
                        REJOIN < incoming.first - car.seen < ABSENCE
                        and livery_match(incoming, [prior, car], hue, memories) is not prior) for car in rivals):
                    review.add(key)
                    continue
        links[key] = old
    if len(open_tracks) >= 2:
        for key, car in candidates.items():
            if key in links or key in paired or not car.confirmed:
                continue
            eligible, winner = _staggered_return(car, open_tracks, memories, candidates)
            if not eligible and car.confidence is None:
                continue
            if car.confidence is None:
                car.confidence = ReturnConfidence()
            # Do not bypass a competing claim or a different eligible history.
            if winner is not None and (
                    winner in links.values() or any(k != key for k in contenders.get(winner, ()))
                    or (key in options and options[key] != [winner])):
                winner = None
            if car.confidence.confirm(car.trail[-1][0], winner):
                links[key] = winner
                review.discard(key)
            else:
                review.add(key)
    if memories:
        _pale_returns(open_tracks, candidates, memories, links, review, options, contenders)
    return links, review


def _traversed(track: Track, before: Observation, after: Observation, age: float,
               cutoff: float, radius: float) -> bool:
    """Find both endpoints on one earlier pass, in order, within one trail sample."""
    history = list(track.trail)
    for index, (start, anchor) in enumerate(history):
        if start > cutoff:
            break
        if dist(anchor.center, before.center) > radius * before.size:
            continue
        last = start
        for end, point in history[index + 1:index + 6]:
            if end - last > .15 or end - start > age + .075:
                break
            last = end
            if abs(end - start - age) <= .075 and dist(point.center, after.center) <= radius * after.size:
                return True
    return False


def _bright_neutral(obs: Observation) -> bool:
    return neutral_tone(obs.chroma) and obs.markings is not None and obs.markings[1] >= .8


def _previous_return(car: Track, at: float, timed: bool) -> tuple[tuple[float, Observation], ...] | None:
    """Return nearby samples in elapsed time, or None for ordinary matching."""
    deadline = REJOIN + ROUTE_GRACE if timed else REJOIN
    if (not car.confirmed or car.uncertain or not .4 < at - car.seen <= deadline
            or car.observation.size > 20 or car.paint is not None
            or len(car.signature) != 11 or car.signature[10] <= .55
            or not neutral_tone(car.tone)):
        return None
    history = list(car.trail)
    for i in range(len(history) - 3, -1, -1):
        left, anchor = history[i]
        start, first = history[i + 1]
        if not .4 < start - left <= REJOIN or not near_route(anchor, car.observation):
            continue
        end, second = history[i + 2]
        if (end - start <= .15 and _bright_neutral(first) and _bright_neutral(second)
                and near_route(first, second)):
            # An empty window still rules out the stale motion prediction.
            elapsed = at - car.seen
            return tuple((t, obs) for t, obs in history[i + 1:] if abs(t - left - elapsed) <= .25)
    return None


def _route_options(anchors, visible, blocked):
    """Keep the historical timestamps supporting each available match."""
    options = {}
    for i, sample in enumerate(visible):
        if i in blocked or not neutral_tone(sample.chroma):
            continue
        for key, route in anchors.items():
            matches = {t for t, old in route if matches_route_view(old, sample, visible)}
            if matches:
                options[key, i] = matches
    return options


def _same_approach(route, matches, prior: Observation, sample: Observation) -> bool:
    """Late sightings must match the same historical view and its approach direction."""
    travel = dist(prior.center, sample.center)
    for (start, before), (end, old) in pairwise(route):
        if end not in matches or end - start > .15:
            continue
        step = dist(before.center, old.center)
        forward = sum((b - a) * (d - c) for a, b, c, d in zip(
            before.center, old.center, prior.center, sample.center))
        if step > 1 and forward >= .8 * step * travel:
            return True
    return False


def _fast_return(car: Track, at: float, candidate: Observation, tracks) -> bool:
    """Bridge only jumps too long for the lap clock to interpolate."""
    old = car.observation
    age = at - car.seen
    if (not old.chroma or not candidate.chroma or dist(old.chroma, candidate.chroma) > .08
            or not .7 < candidate.size / old.size < 2.5):
        return False
    speed = hypot(*car.velocity)
    travel = dist(old.center, candidate.center)
    forward = sum((b - a) * v for a, b, v in zip(old.center, candidate.center, car.velocity))
    if (travel <= MAX_PASSAGE_STEP or not .7 * speed * age < travel < 2.5 * speed * age
            or forward < .95 * travel * speed):
        return False
    if hypot(*old.chroma) >= .14:
        if car.paint is not None and candidate.palette:
            pigment = max(candidate.palette[:8])
            if pigment > .25 and candidate.palette.index(pigment) != car.paint:
                return False
        return (candidate.size < 1.4 * old.size and travel < 1.5 * speed * age
                and _traversed(car, old, candidate, age, car.seen - 1, 1.))
    # Neutral bodywork offers little colour evidence. Require two independent
    # examples of the segment and comparable light/dark body proportions.
    if (car.paint is not None or max(hypot(*old.chroma), hypot(*candidate.chroma)) > .075
            or len(old.palette) != 11 or len(candidate.palette) != 11
            or dist(old.palette, candidate.palette) > .25):
        return False
    passes = 0
    for other in tracks:
        if (other is not car and other.confirmed and not other.uncertain
                and _traversed(other, old, candidate, age, car.seen - 1, 1.5)):
            passes += 1
            if passes == 2:
                return True
    return False


def _passing_stationary(old: Track, new: Track, sample: Observation, at: float) -> bool:
    """Keep the stationary centre while a moving car shares its contour."""
    if (at - old.seen > .2 or new.shared_with not in (None, old.key)
            or len(old.trail) < 4 or len(new.trail) < 2):
        return False
    parked = old.observation
    x, y, w, h = sample.box
    cx, cy = parked.center
    if any(old.seen - t > .4 or dist(view.center, parked.center) > 2
           for t, view in islice(reversed(old.trail), 4)):
        return False
    if not (x <= cx <= x + w and y <= cy <= y + h):
        # The passing car can emerge first. Keep its disputed position out
        # of both clocks until the stopped car has its own detection again.
        offset = dist(sample.center, parked.center)
        return (new.shared_with == old.key and offset > .5 * parked.size
                and dist(sample.center, new.observation.center) < offset)
    # Shared centres update motion only. Compare with the last separate views.
    start, before = new.trail[-2]
    end, approach = new.trail[-1]
    if end - start > .15 or abs(old.seen - end) > .1:
        return False
    travel = dist(before.center, approach.center)
    closing = dist(before.center, parked.center) - dist(approach.center, parked.center)
    if travel < approach.size or closing < .8 * travel:
        return False
    if not all(view.contour_area and view.contour_area > 0 for view in (parked, approach, sample)):
        return False
    total = parked.contour_area + approach.contour_area
    return abs(sample.contour_area - total) <= .15 * total


def _merged_pair(pair, sample, index, choices, at):
    """Do not let confirmation priority take a box dominated by the newer car."""
    if len(pair) != 2 or pair[0].confirmed == pair[1].confirmed or len(sample.palette) != 11:
        return None
    old, new = pair if pair[0].confirmed else reversed(pair)
    a, b = old.observation, new.observation
    if new.shared_with != old.key:
        if old.seen != new.seen or at - old.seen > .2 or dist(a.center, b.center) > 2 * max(a.size, b.size):
            return None
    if any(j != index and key in (old.key, new.key) and score < 1 for score, key, j in choices):
        return None
    if _passing_stationary(old, new, sample, at):
        return old.key, new.key
    if any(len(car.trail) < 7 or len(car.signature) != 11 for car in pair):
        return None
    if sample.size < max(1.15 * a.size, .85 * b.size):
        return None
    dark = sample.palette[10]
    if abs(dark - new.signature[10]) > .15 or abs(dark - old.signature[10]) < .30:
        return None
    return (old.key, new.key) if _seen_apart(old, new) else None


def _split_rival(contenders, sample):
    """After a merged box, protect each clear colour from the other prediction."""
    if len(contenders) < 2 or not sample.chroma or hypot(*sample.chroma) < .10:
        return None
    large = max((car.observation for car in contenders), key=lambda obs: obs.size)
    if large.size < 1.5 * sample.size or not neutral_tone(large.chroma):
        return None
    # A car from an adjacent lane can also fall inside the motion search.
    pair = [car for car in contenders if dist(car.observation.center, large.center) <= large.size]
    if len(pair) != 2 or any(not car.tone or hypot(*car.tone) < .14 for car in pair):
        return None
    first, second = (tone_distance(car.tone, sample.chroma) for car in pair)
    if min(first, second) < .055 and max(first, second) > .12:
        return pair[0] if first > second else pair[1]
    return None


def _split_choices(tracks, at, candidates, choices):
    # A single box can persist past the initial prediction window. Keep the
    # same pair eligible while both tracks still have a plausible score.
    sharing = {car.shared_with for car in tracks.values() if car.shared_with is not None}
    by_box = {}
    for _, key, i in choices:
        car = tracks[key]
        if at - car.seen <= .2 or key in sharing:
            by_box.setdefault(i, []).append(car)

    blocked, shared = set(), {}
    for i, nearby in by_box.items():
        if len(nearby) < 2:
            continue
        sample = candidates[i]
        pair = _merged_pair(nearby, sample, i, choices, at)
        if pair:
            old, new = pair
            blocked.add((old, i))
            shared[new, i] = old
            continue
        contenders = [car for car in nearby if car.confirmed and at - car.seen <= PREDICTION_HORIZON]
        rival = _split_rival(contenders, sample)
        if rival is not None:
            blocked.add((rival.key, i))
    if blocked:
        choices = [choice for choice in choices if choice[1:] not in blocked]
    return choices, shared


def _fast_links(tracks, at, candidates, choices, protected):
    # Preserve current assignments. Only stale predictions can be displaced.
    reliable = [(k, i) for score, k, i in choices
                if at - tracks[k].seen <= PREDICTION_HORIZON or score < .6]
    blocked = protected | {i for _, i in reliable}
    assigned = {k for k, _ in reliable}
    options = [(key, i) for key, car in tracks.items()
               if key not in assigned and car.confirmed and not car.uncertain
               and PREDICTION_HORIZON < at - car.seen <= .3
               for i, obs in enumerate(candidates) if i not in blocked
               and _fast_return(car, at, obs, tracks.values())]
    return _unique_links(options)


def _unique_links(options):
    return [(key, i) for key, i in options
            if sum(k == key or j == i for k, j in options) == 1]


def _within_split_radius(a: Observation, b: Observation) -> bool:
    return dist(a.center, b.center) < max(18, .7 * (a.size + b.size))


def _reject_clock_match(car: Track, at: float, candidate: Observation, score: float,
                        visible: Iterable[Observation], *, selected: bool, reviewed: bool) -> bool:
    """Keep a weak return or a fragment of another car off a running clock."""
    age = at - car.seen
    if selected:
        return age > CONFIRM and score > 1.5
    if (not reviewed or age <= PREDICTION_HORIZON or len(car.signature) != 11
            or car.signature[9] <= .25 or not neutral_tone(car.tone)):
        return False
    old = car.observation
    # A following car can reach the same exit after the first car has left.
    travel = hypot(*car.velocity) * PREDICTION_HORIZON
    if (score > 1.5 and travel > 2 * old.size and neutral_tone(candidate.chroma)
            and (car.signature[9] > .5 or dist(old.center, candidate.center) < travel)):
        return True
    if not neutral_tone(old.chroma) or len(candidate.palette) != 11:
        return False
    # A bright patch beside a smaller coloured fragment can be part of one car.
    return candidate.palette[9] < .25 or any(
        other.size < candidate.size and other.chroma and hypot(*other.chroma) >= .25
        and _within_split_radius(candidate, other) for other in visible)


def _protected_match(car, at, candidate, score):
    """Do not interrupt a precise match when the same paint gains saturation."""
    prior = car.tone or car.observation.chroma
    if not prior or dist(prior, candidate.chroma) <= .16:
        return True
    paint = car.paint
    age = at - car.seen
    if (age > PREDICTION_HORIZON or score >= .1 or not _strong_history(car) or paint is None
            or paint >= len(candidate.palette) or candidate.palette[paint] <= .25
            or tone_distance(candidate.chroma, prior) >= .055):
        return False
    if age <= .05 and score < 0:
        return True
    # A mixed box can skew motion. Require repeated evidence from the approach.
    recent = islice(reversed(car.trail), 4)
    return sum(1 for t, obs in recent if at - t <= .4 and obs.chroma
               and paint < len(obs.palette) and obs.palette[paint] > .25
               and dist(obs.chroma, candidate.chroma) < .075) >= 2


class Attendance:
    """Track temporary identities. Do not turn a missed detection into a passage."""

    def __init__(self, *, selected_only=False):
        self.selected_only = selected_only
        self.tracks: dict[int, Track] = {}
        self.serial = 0
        self.last = None
        self._pending_returns: dict[int, tuple[Observation, set[float]]] = {}

    def _check_returns(self, at, anchors, visible, blocked, choices):
        """Reserve one unclaimed view. Only a second moving view can restart a track."""
        previous, self._pending_returns = self._pending_returns, {}
        # A provisional neighbour with its own distinct box no longer needs
        # its fallback. Keep every unresolved or confirmed claim protected.
        for _, key, i in choices:
            rival = self.tracks[key]
            if rival.confirmed or rival.seen != at or not separate_neighbour(visible[i], rival.observation):
                blocked.add(i)
        reserved = set()
        options = _route_options(anchors, visible, blocked)
        for key, i in _unique_links(options):
            sample = visible[i]
            matches = options[key, i]
            if key not in previous:
                self._pending_returns[key] = sample, matches
                reserved.add(i)
                continue
            car = self.tracks[key]
            prior, earlier = previous[key]
            if not 1 < dist(prior.center, sample.center) <= sample.size:
                continue
            if at - car.seen > REJOIN and not _same_approach(anchors[key], matches & earlier, prior, sample):
                continue
            car.update(at, sample, visible)
            reserved.add(i)
        return reserved

    def _make_room(self, at: float, interval: float, pending: frozenset[int], *, born: bool) -> bool:
        """Recycle one expired choice or allow one extra automatic arrival."""
        limit = MAX_CARS * 2
        if len(self.tracks) != limit:
            return len(self.tracks) < limit
        if self.selected_only:
            # Keep old colour evidence until a real arrival has no provisional slot.
            if any(not car.confirmed for car in self.tracks.values()):
                return False
            oldest = min(self.tracks.values(), key=lambda car: car.seen)
            if at - oldest.seen <= REJOIN:
                return False
            del self.tracks[oldest.key]
            return True
        # The caller's snapshot predates this frame's expiry pass.
        if pending.isdisjoint(self.tracks):
            return False
        # A second arrival can precede the next expiry by a single capture.
        if born and 0 < interval <= PREDICTION_HORIZON and any(
                car.confirmed and at + interval - car.seen >= ABSENCE for car in self.tracks.values()):
            return True
        # Two tracks may describe one exit. Keep both until identity is resolved.
        for key in pending:
            car = self.tracks.get(key)
            if car is None or not car.confirmed or car.uncertain or not CONFIRM < at - car.seen <= REJOIN:
                continue
            if any(prior.key not in pending and prior.confirmed and not prior.uncertain
                   and car.first - prior.seen > REJOIN and near_route(prior.observation, car.observation)
                   for prior in self.tracks.values()):
                return True
        return False

    def _score_candidates(self, at, visible, rivals, reviewed, timed):
        # A missing car can emerge beside a rival. Keep a plausible return
        # available for confirmation instead of feeding it into a different track.
        missing = [car.tone for car in self.tracks.values()
                   if car.confirmed and not car.uncertain and at - car.seen > REJOIN
                   and car.tone and hypot(*car.tone) >= .14]
        protected = {i for i, o in enumerate(visible)
                     if missing and o.chroma and hypot(*o.chroma) >= .10
                     and any(tone_distance(tone, o.chroma) < .055 for tone in missing)}
        choices, anchors = [], {}
        for key, car in self.tracks.items():
            joint = _shared_loss(car, at, self.tracks.values(), reviewed)
            # An unselected light can compete for a fresh token. A driver's
            # existing clock cannot follow either car lost in the same place.
            if joint and not (self.selected_only and key not in timed
                              and car.pigment[1] <= .1 and car.observation.size <= 20):
                continue
            if _needs_livery_check(car, at, rivals):
                continue
            anchor = None if joint else _previous_return(car, at, not self.selected_only and key in timed)
            if anchor is not None:
                anchors[key] = anchor
                continue
            for i, candidate in enumerate(visible):
                if joint and not _bright_neutral(candidate):
                    continue
                score = car.score(at, candidate)
                if score is None:
                    continue
                if key in timed and _reject_clock_match(
                        car, at, candidate, score, visible, selected=self.selected_only, reviewed=key in reviewed):
                    continue
                if i in protected and not _protected_match(car, at, candidate, score):
                    continue
                choices.append((score, key, i))
        return choices, anchors, protected

    def _clashes(self, at, choice, choices, matched, used):
        """Find indistinguishable rivals with no close alternative still available."""
        score, key, i = choice
        car = self.tracks[key]
        if not (car.confirmed and at - car.seen < .2):
            return []
        clashes = []
        for cost, other, j in choices:
            if i != j or key == other or other in matched:
                continue
            rival = self.tracks[other]
            if (rival.confirmed and at - rival.seen < .2 and abs(cost - score) < .065
                    and car.paint == rival.paint
                    and sum(abs(a - b) for a, b in zip(car.signature, rival.signature)) < .2):
                clashes.append(other)
        if clashes and any(j != i and j not in used and other in clashes and cost < score + .15
                           for cost, other, j in choices):
            return []
        return clashes

    def _match_tracks(self, at, visible, choices, anchors, protected):
        choices, shared = _split_choices(self.tracks, at, visible, choices)
        used, matched = set(), set()
        for key, i in _fast_links(self.tracks, at, visible, choices, protected):
            self.tracks[key].update(at, visible[i], visible)
            matched.add(key)
            used.add(i)
        for choice in sorted(choices):
            _, key, i = choice
            if key in matched or i in used:
                continue
            clashes = self._clashes(at, choice, choices, matched, used)
            if clashes:
                for k in [key, *clashes]:
                    self.tracks[k].uncertain = True
                    matched.add(k)
                used.add(i)
                continue
            car = self.tracks[key]
            if not car.uncertain:
                car.update(at, visible[i], visible, shared_with=shared.get((key, i)))
                used.add(i)
            matched.add(key)

        if anchors or self._pending_returns:
            used.update(self._check_returns(at, anchors, visible, protected | used, choices))
        return used

    def _admit_tracks(self, at, visible, used, interval, pending):
        before = self.serial
        for i, candidate in enumerate(visible):
            if i in used:
                continue
            # Split bodywork often produces a second small box for a few frames.
            if any(car.seen == at and _within_split_radius(car.observation, candidate)
                   for car in self.tracks.values()):
                continue
            if not self._make_room(at, interval, pending, born=self.serial > before):
                break
            self.serial += 1
            self.tracks[self.serial] = Track(self.serial, at, at, candidate, candidate.center)

    def update(self, at: float, candidates: list[Observation], *, rivals: tuple[Track, ...] = (),
               reviewed: frozenset[int] = frozenset(), pending: frozenset[int] = frozenset(),
               timed: Collection[int] = ()) -> list[Track]:
        if self.last is not None and at <= self.last:
            raise ValueError('Capture time must advance.')
        interval = at - self.last if self.last is not None else 0.
        if interval > PREDICTION_HORIZON:
            self._pending_returns.clear()
        self.last = at
        # Scores, conflicting claims and admissions share one stable order.
        visible = tuple(sorted(candidates, key=Observation.priority))
        for key, car in list(self.tracks.items()):
            age = at - car.seen
            if age >= ABSENCE or (not car.confirmed and (age > .25 or at - car.first > 3)):
                del self.tracks[key]

        choices, anchors, protected = self._score_candidates(at, visible, rivals, reviewed, timed)
        used = self._match_tracks(at, visible, choices, anchors, protected)
        self._admit_tracks(at, visible, used, interval, pending)
        return [car for car in self.tracks.values() if car.confirmed]


class Gate:
    """Accept observed passages through a finite line, once per circuit."""

    def __init__(self, finish):
        self.line = FinishLine(*finish)
        self.previous = None
        self.prior_side = 0.
        self.start = None
        self.direction = None
        self.away = False

    def observe(self, at, point):
        current = self.line.coordinates(point)
        previous = self.previous
        self.previous = (at, point, current) if current else None
        if not current or not previous:
            self.start = None
            self.prior_side = 0.
            return
        t, old, before = previous
        if not 0 < at - t <= .4 or dist(old, point) > min(MAX_PASSAGE_STEP, 25 + 2600 * (at - t)):
            self.start = None
            self.prior_side = 0.
            return
        if abs(current[1]) * self.line.length > 45:
            self.away = True
        fraction, slide = passage(self.prior_side, before, current)
        self.prior_side = before[1]
        if slide:
            self.start = None
        if fraction is None:
            return
        direction = current[1] < 0
        if self.direction is not None and direction != self.direction:
            if self.away:
                self.start = None
            return
        passed = t + fraction * (at - t)
        if self.start is not None and (not self.away or passed - self.start < 1):
            return
        start, self.start = self.start, passed
        self.away = False
        self.direction = direction
        if start is not None:
            return passed, passed - start
