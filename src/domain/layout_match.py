"""Compare complete reviewed outlines without changing metric scale."""

from dataclasses import dataclass
from math import dist

from .registration import Alignment, Landmark, fit_alignment
from .track_library import Ring


@dataclass(frozen=True)
class Pose:
    anchors: tuple[Landmark, ...]
    checks: tuple[Landmark, ...]
    alignment: Alignment
    method: str


@dataclass(frozen=True)
class Match:
    status: str
    pose: Pose | None = None
    score: float = 0.
    support: int = 0
    conflicts: int = 0
    unmatched: tuple = ()


def estimate(pairs: list[Landmark], method: str) -> Pose | None:
    """Reserve a spatial sample for diagnostics. These are not surveyed points."""
    if len(pairs) < 4:
        return None
    pairs = list(dict.fromkeys(pairs))
    spread = []
    while pairs and len(spread) < 32:
        index = max(range(len(pairs)), key=lambda i: min(
            (dist(x.local, pairs[i].local) for x in spread), default=0.))
        spread.append(pairs.pop(index))
    anchors = tuple(p for i, p in enumerate(spread) if i % 4 != 3)
    checks = tuple(spread[3::4])
    try:
        alignment = fit_alignment(anchors, checks)
    except ValueError:
        return None
    return Pose(anchors, checks, alignment, method)


def _ring_pairs(local, target):
    # Either winding is allowed in a map. Reflected transforms are never fitted.
    for sequence in (target, target[::-1]):
        for i in range(len(sequence)):
            yield [Landmark(a, b) for a, b in zip(local, sequence[i:] + sequence[:i])]


def _islands(local, target, pose):
    remaining = list(target)
    pairs = []
    for ring in local:
        def error(candidate):
            return max(dist(pose.alignment.project(p.local), p.target) for p in candidate)
        choice = min(((i, items) for i, other in enumerate(remaining) if len(other) == len(ring)
                      for items in _ring_pairs(ring, other)
                      if dist(pose.alignment.project(items[0].local), items[0].target) <= .10), key=lambda c: error(c[1]), default=None)
        if not choice or error(choice[1]) > .10:
            return None
        remaining.pop(choice[0])
        pairs.extend(choice[1])
    return pairs


def outline_match(local: Ring, islands: tuple[Ring, ...], target: Ring,
                  exclusions: tuple[Ring, ...]) -> Match:
    if len(local) < 4 or len(local) != len(target) or len(islands) != len(exclusions):
        return Match('unknown')
    fits = []
    for pairs in _ring_pairs(local, target):
        if any(abs(dist(a.local, b.local) - dist(a.target, b.target)) > .14
               for a, b in zip(pairs, pairs[1:] + pairs[:1])):
            continue
        # Test orientation before fitting the full ring.
        seed = pairs[::max(1, len(pairs)//8)]
        pose = estimate(seed, 'outline')
        if not pose or any(dist(pose.alignment.project(p.local), p.target) > .10 for p in pairs):
            continue
        extra = _islands(islands, exclusions, pose)
        if extra is None:
            continue
        pose = estimate((pairs + extra)[:128], 'outline')
        if not pose:
            continue
        residual = max(dist(pose.alignment.project(p.local), p.target) for p in pairs + extra)
        if residual <= .08 and abs(1 - pose.alignment.scale_ratio) <= .025:
            fits.append(Match('review', pose, 1 - residual, len(pairs + extra)))
    if len(fits) > 1:
        return Match('ambiguous')
    return fits[0] if fits else Match('unknown')
