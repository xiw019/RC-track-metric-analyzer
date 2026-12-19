"""Appearance evidence from rectified floors. Persist sparse features, never frames."""

import base64
from math import dist

import cv2
import numpy as np

from ..domain.layout_match import Match, estimate, outline_match
from ..domain.registration import Landmark

VERSION = 'floor1'


def fingerprint(image, ppm, origin=(0., 0.)):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(120 / ppm, 1152 / max(gray.shape))
    if min(gray.shape) * scale < 32:
        return None
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    features, descriptors = cv2.SIFT_create(nfeatures=800, contrastThreshold=.022).detectAndCompute(gray, None)
    if descriptors is None or len(features) < 12:
        return None
    points = np.asarray([k.pt for k in features]) / (ppm * scale) + origin
    packed = np.clip(descriptors, 0, 255).astype(np.uint8)
    return dict(version=VERSION, points=points.round(5).tolist(),
                descriptors=base64.b64encode(packed.tobytes()).decode('ascii'))


def _decode(data):
    points = np.float64(data['points'])
    descriptors = np.frombuffer(base64.b64decode(data['descriptors']), np.uint8)
    if not 12 <= len(points) <= 1000 or points.shape != (len(points), 2) or not np.isfinite(points).all():
        raise ValueError('Invalid track descriptors.')
    return points, descriptors.reshape(len(points), 128).astype(np.float32)


def _unique(query, target):
    return {a.queryIdx: a.trainIdx for a, b in cv2.BFMatcher().knnMatch(query, target, k=2)
            if a.distance < .82 * b.distance}


def _consensus(a, b):
    # Deterministic metric hypotheses. No reflection or free scale.
    count = min(len(a), 60)
    i, j = np.triu_indices(count, 1)
    u, v = a[j] - a[i], b[j] - b[i]
    length = np.linalg.norm(u, axis=1)
    good = (length > .45) & (np.abs(length - np.linalg.norm(v, axis=1)) < .14)
    if not good.any():
        return []
    u, v, i = u[good], v[good], i[good]
    angle = np.arctan2(v[:, 1], v[:, 0]) - np.arctan2(u[:, 1], u[:, 0])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.stack((c, s, -s, c), axis=1).reshape(-1, 2, 2)
    offset = b[i] - (a[i, None, :] @ rotation)[:, 0]
    errors = np.linalg.norm(a @ rotation + offset[:, None] - b, axis=2)
    mask = errors < .115
    best = np.argmax(mask.sum(axis=1) - np.minimum(errors, .115).mean(axis=1))
    return np.flatnonzero(mask[best])


def visual_match(query, target):
    if not query or not target or query.get('version') != VERSION or target.get('version') != VERSION:
        return Match('unknown')
    a, left = _decode(query)
    b, right = _decode(target)
    reverse = _unique(right, left)
    matches = []
    for i, j in _unique(left, right).items():
        if reverse.get(j) == i and all(dist(a[i], a[x]) > .09 and dist(b[j], b[y]) > .09
                                       for x, y in matches):
            matches.append((i, j))
        if len(matches) >= 100:
            break
    if len(matches) < 7:
        return Match('unknown')
    i, j = zip(*matches)
    local, ref = a[list(i)], b[list(j)]
    indices = _consensus(local, ref)
    count = len(indices)
    conflicts = len(matches) - count
    if count < max(7, .40 * len(matches)):
        return Match('unknown', support=count, conflicts=conflicts)
    keep = np.ones(len(matches), bool)
    keep[indices] = False
    if conflicts >= 6 and len(_consensus(local[keep], ref[keep])) >= .7 * count:
        return Match('ambiguous', support=count, conflicts=conflicts)
    pose = estimate([Landmark(tuple(local[k]), tuple(ref[k])) for k in indices], 'features')
    if not pose:
        return Match('unknown')
    fit = pose.alignment
    area = cv2.contourArea(np.float32(fit.support_m))
    errors = fit.fit_errors_m + fit.check_errors_m
    if (area < .4 or abs(fit.scale_ratio - 1) > .04 or max(errors) > .15
            or np.median(errors) > .065):
        return Match('unknown', support=count, conflicts=conflicts)
    score = .55 + .25 * count / len(matches) + .20 * min(count / 25, 1)
    return Match('review', pose, score, count, conflicts, tuple(map(tuple, local[keep])))

def _rings(data):
    return tuple(map(tuple, data.get('outer', ()))), tuple(tuple(map(tuple, ring))
                                                         for ring in data.get('holes', ()))


def compare(query, target):
    left, islands = _rings(query)
    right, exclusions = _rings(target)
    geometry = outline_match(left, islands, right, exclusions)
    visual = visual_match(query.get('features'), target.get('features'))
    if visual.pose:
        # A shared room with moved internal barriers is not the same course.
        if (islands and exclusions and not geometry.pose and geometry.status != 'ambiguous'):
            return Match('conflict')
        if geometry.pose and any(dist(geometry.pose.alignment.project(p.local), p.target) > .25
                                 for p in visual.pose.anchors):
            return Match('conflict')
        return visual
    if query.get('features') and target.get('features') and geometry.pose:
        return Match('conflict')
    return geometry if geometry.status != 'unknown' else visual


def rank(query, references):
    """Return only reviewable poses. A close second cannot be confirmed."""
    ranked = []
    reasons = set()
    for key, target in references.items():
        match = compare(query, target)
        reasons.add(match.status)
        if match.pose:
            ranked.append((key, match))
    ranked.sort(key=lambda item: -item[1].score)
    if len(ranked) > 1 and ranked[0][1].score - ranked[1][1].score < .08:
        return 'ambiguous', ranked
    if ranked:
        return 'review', ranked
    for reason in ('conflict', 'ambiguous'):
        if reason in reasons:
            return reason, []
    return 'unknown', []
