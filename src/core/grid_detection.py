"""Find a Mini-Z tile grid in one camera image without seed points.

Floor seams are weak edges next to much stronger rails and walls. Pairs of
adjacent weak lines propose single tiles. Each proposal must then grow into a
lattice of measured seam crossings, so a proposal is only a place to look.
A pixel in the result is always the measured crossing of two seams, never
a point that the lattice only predicts.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .frame_reader import median_background
from .seam_detection import _HALF, _OFFSETS, _PITCH, _patches
from .tile_fit import _correct, _error, _lens, _solve, cell_skew

_WORK = 1280        # long side used to propose tiles
_REACH = 4          # crossings within this many tiles predict the next one
_JUMP = 3           # rails and stickers hide crossings: look this far past them
_LIMIT = 40         # tiles from the seed in any direction
_ENOUGH = 20        # crossings. Fewer can fit a floor at a false scale
_AGREE = 4          # tiles that lead to one lattice end the search
_SKEW = .08         # deviation from square tiles seen by a camera. Floors stay below .045, false lattices exceed .10
_MAX_POINTS = 96    # the tile fit accepts at most this many


def stack_frames(frames, reference=0, *, cancel=None):
    """Median of the frames after each one is aligned to the reference frame.

    Moving cars and compression noise hide seams in a single frame. A frame is
    used only if it aligns well, so a hand-held clip keeps its nearby frames
    and a fixed camera keeps them all. Pixels stay in reference coordinates.
    """
    base = frames[reference]
    scale = 640 / max(base.shape[:2])

    def small(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(gray, (0, 0), 1.).astype(np.float32)

    target = small(base)
    size = np.diag([scale, scale, 1.])
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    aligned = [base]
    for k, frame in enumerate(frames):
        if cancel is not None and cancel.is_set():
            return base
        if k == reference or frame.shape != base.shape:
            continue
        try:
            score, warp = cv2.findTransformECC(target, small(frame), np.eye(3, dtype=np.float32),
                                               cv2.MOTION_HOMOGRAPHY, stop, None, 5)
        except cv2.error:
            continue
        if score < .9:
            continue
        matrix = np.linalg.inv(size) @ warp.astype(np.float64) @ size
        moved = cv2.warpPerspective(frame, matrix, base.shape[1::-1],
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
        if np.median(np.abs(small(moved) - target)) < 4:
            aligned.append(moved)
    if len(aligned) < 3:
        return base
    return median_background(aligned)


def grid_views(path, reference, frame_count, *, cancel=None):
    """Try a clean floor first. Only prepare the local view if needed."""
    near = {reference + step for k in (4, 8, 12) for step in (-k, k)}
    wanted = near | set(np.linspace(0, frame_count - 1, 12).astype(int)) | {reference}
    samples = {}
    cap = cv2.VideoCapture(str(path))
    try:
        for index in sorted(i for i in wanted if 0 <= i < frame_count):
            if cancel is not None and cancel.is_set():
                return
            if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                continue
            ok, image = cap.read()
            if ok:
                samples[index] = image
    finally:
        cap.release()
    if reference not in samples:
        raise ValueError('Could not read this frame. Try another frame.')
    base = samples.pop(reference)
    local = [base] + [image for i, image in samples.items() if abs(i - reference) <= 12]
    distinct = len(local) < len(samples) + 1
    full = stack_frames([base, *samples.values()], cancel=cancel)
    del samples
    yield full
    if full is base:
        return
    if distinct and len(local) >= 3:
        close = stack_frames(local, cancel=cancel)
        if close is not base:
            yield close
    yield base


def grid_attempts(views, dotted=None, *, cancel=None):
    """Try ordinary seams first. Reuse the aligned views for dotted mats.

    Explicit True or False restricts the search to one seam pattern.
    The second pass only needs grayscale and never reopens the recording.
    """
    retry = []
    for image in views:
        if cancel is not None and cancel.is_set():
            return
        yield image, bool(dotted)
        if cancel is not None and cancel.is_set():
            return
        if dotted is None:
            retry.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image)
    for gray in retry:
        if cancel is not None and cancel.is_set():
            return
        yield gray, True


def _weak_edges(gray):
    """Faint edge pixels and their line angles, away from rails, walls and people."""
    scale = min(1., _WORK / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.)
    gx, gy = cv2.Scharr(smooth, cv2.CV_32F, 1, 0), cv2.Scharr(smooth, cv2.CV_32F, 0, 1)
    strong = cv2.dilate((np.hypot(gx, gy) > 6*32).astype(np.uint8), np.ones((9, 9), np.uint8))
    edges = cv2.Canny(cv2.convertScaleAbs(smooth), 4, 10, L2gradient=True)
    edges[strong > 0] = 0
    y, x = np.nonzero(edges)
    # A seam runs at right angles to the brightness gradient.
    angle = (np.arctan2(gy[y, x], gx[y, x]) + np.pi/2) % np.pi
    return np.column_stack((x, y)).astype(np.float64), angle, scale


def _dotted_seams(gray):
    """Points on thin dark dotted lines and the line angle at each point.

    Interlocking mats join with teeth. In a camera image the joint is a row of
    dark dots, not an edge, and `_weak_edges` does not find it. Smooth the dark
    spots into a ridge and keep the ridge crest.
    """
    scale = min(1., _WORK / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    spots = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
    # Rails, walls and people give wide strong responses.
    strong = cv2.dilate((cv2.GaussianBlur(spots, (0, 0), 2.) > 9).astype(np.uint8), np.ones((9, 9), np.uint8))
    ridge = cv2.GaussianBlur(np.minimum(spots, 10.), (0, 0), 4.)
    xx = cv2.Sobel(ridge, cv2.CV_32F, 2, 0, ksize=5)
    yy = cv2.Sobel(ridge, cv2.CV_32F, 0, 2, ksize=5)
    xy = cv2.Sobel(ridge, cv2.CV_32F, 1, 1, ksize=5)
    mean, spread = (xx + yy) / 2, np.sqrt(np.maximum(((xx - yy) / 2)**2 + xy**2, 0))
    across, along = mean - spread, mean + spread
    # The ridge runs along the direction of least curvature.
    angle = .5 * np.arctan2(2*xy, xx - yy)
    nx, ny = -np.sin(angle), np.cos(angle)
    h, w = ridge.shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    one = cv2.remap(ridge, gx + 2*nx, gy + 2*ny, cv2.INTER_LINEAR)
    two = cv2.remap(ridge, gx - 2*nx, gy - 2*ny, cv2.INTER_LINEAR)
    crest = ((ridge > one) & (ridge > two) & (-across > np.percentile(-across, 60))
             & (-across > np.abs(along)) & (strong == 0))
    y, x = np.nonzero(crest)
    return np.column_stack((x, y)).astype(np.float64), angle[y, x] % np.pi, scale


def _cross(a, b):
    """Intersection of two lines given as (point, unit direction)."""
    (p, d), (q, e) = a, b
    det = d[0]*e[1] - d[1]*e[0]
    if abs(det) < .2:
        return None
    t = ((q[0]-p[0])*e[1] - (q[1]-p[1])*e[0]) / det
    return p + t*d


def _window_lines(points, angle, corner, window):
    """Seam lines through one window as (point, direction, strength)."""
    x, y = points.T
    left, top = corner
    inside = np.flatnonzero((x >= left) & (x < left + window) & (y >= top) & (y < top + window))
    if len(inside) < 60:
        return []
    # Two dominant directions in a 6 degree circular histogram.
    bins = np.bincount((angle[inside] / np.pi * 30).astype(int) % 30, minlength=30).astype(float)
    soft = bins + .5*(np.roll(bins, 1) + np.roll(bins, -1))
    first = int(soft.argmax())
    gap = np.minimum((np.arange(30) - first) % 30, (first - np.arange(30)) % 30)
    second = int(np.where(gap >= 5, soft, 0).argmax())
    centre = corner + window/2
    lines = []
    for peak in (first, second):
        middle = (peak + .5) * np.pi / 30
        turn = (angle[inside] - middle + np.pi/2) % np.pi - np.pi/2
        group = points[inside[np.abs(turn) < np.radians(14)]]
        if len(group) < 25:
            continue
        # The true direction gives the sharpest profile across the seams.
        best = None
        for delta in np.radians(np.arange(-8, 9, 2)):
            theta = middle + delta
            normal = np.array([-math.sin(theta), math.cos(theta)])
            offset = (group - centre) @ normal
            profile = np.bincount(((offset + window) / 2).astype(int), minlength=window).astype(float)
            profile = np.convolve(profile, [.5, 1, .5], 'same')
            sharp = float(np.square(profile).sum())
            if best is None or sharp > best[0]:
                best = sharp, theta, normal, profile
        _, theta, normal, profile = best
        direction = np.array([math.cos(theta), math.sin(theta)])
        for k in range(len(profile)):
            if (profile[k] >= 25 and profile[k] > profile[max(0, k-3):k].max(initial=0)
                    and profile[k] >= profile[k+1:k+4].max(initial=0)):
                lines.append((centre + normal*(2*k + 1 - window), direction, profile[k]))
    return lines


def _mean_direction(lines, guide):
    total = np.zeros(2)
    for _, direction, strength in lines:
        total += strength * direction * (1 if direction @ guide >= 0 else -1)
    return total / np.linalg.norm(total)


def _proposals(points, angle, shape):
    """Parallelograms between adjacent seam lines of two directions."""
    h, w = shape
    window, step = 140, 70
    cells = {}
    for gy, y0 in enumerate(range(0, max(1, h - step), step)):
        for gx, x0 in enumerate(range(0, max(1, w - step), step)):
            found = _window_lines(points, angle, np.array([x0, y0], float), window)
            if found:
                cells[gx, gy] = found
    quads = []
    for (gx, gy), own in cells.items():
        centre = np.array([gx*step + window/2, gy*step + window/2])
        pool = [line for dx in (-1, 0, 1) for dy in (-1, 0, 1) for line in cells.get((gx+dx, gy+dy), [])]
        lead = max(own, key=lambda line: line[2])[1]
        first = [line for line in pool if abs(line[1] @ lead) > math.cos(math.radians(12))]
        other = [line for line in pool if abs(line[1] @ lead) < math.cos(math.radians(30))]
        if len(first) < 2 or len(other) < 2:
            continue
        main = max(other, key=lambda line: line[2])[1]
        other = [line for line in other if abs(line[1] @ main) > math.cos(math.radians(12))]
        ordered = []
        for family, guide in ((first, lead), (other, main)):
            # One direction for the family. A single short line is too noisy.
            direction = _mean_direction(family, guide)
            normal = np.array([-direction[1], direction[0]])
            rows = sorted((float((line[0] - centre) @ normal), line[2]) for line in family)
            merged = []
            for offset, strength in rows:
                if merged and offset - merged[-1][0] < 9:
                    weight = merged[-1][1] + strength
                    merged[-1] = ((merged[-1][0]*merged[-1][1] + offset*strength) / weight, weight)
                else:
                    merged.append((offset, strength))
            ordered.append((direction, normal, [m[0] for m in merged if m[1] >= 60]))
        (d1, n1, o1), (d2, n2, o2) = ordered
        for a, b in zip(o1, o1[1:]):
            for c, d in zip(o2, o2[1:]):
                if not (12 < b - a < 220 and 12 < d - c < 220):
                    continue
                corners = [_cross((centre + n1*u, d1), (centre + n2*v, d2))
                           for u, v in ((a, c), (b, c), (b, d), (a, d))]
                if any(p is None for p in corners):
                    continue
                quad = np.float32(corners)
                if (np.all((quad >= 0) & (quad < (w, h))) and cv2.contourArea(quad) > 150
                        and np.all(np.abs(quad.mean(axis=0) - centre) < window)):
                    quads.append(quad)
    return quads


def _local(known, index):
    """Homography from tile indices to pixels using nearby measured crossings."""
    near = [(k, p) for k, p in known.items()
            if max(abs(k[0]-index[0]), abs(k[1]-index[1])) <= _REACH and k != tuple(index)]
    if len(near) < 4:
        return None, 0
    src = np.float64([k for k, _ in near])
    if len(np.unique(src[:, 0])) < 2 or len(np.unique(src[:, 1])) < 2:
        return None, 0
    centred = src - src.mean(axis=0)
    if np.linalg.matrix_rank(centred, tol=.1) < 2:
        return None, 0
    dst = np.float64([p for _, p in near])
    if len(near) == 4:
        hull = cv2.convexHull(src.astype(np.float32), returnPoints=False)
        if len(hull) < 4:
            return None, 0
        matrix = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    else:
        matrix = cv2.findHomography(src, dst, 0)[0]
    if matrix is None or not np.isfinite(matrix).all():
        return None, 0
    return matrix, len(near)


def _seam(patch, usable):
    """Seam offset and strength along x. Rows under a rail or sticker do not count."""
    p, ok = patch[4:-4, :], usable[4:-4, :]
    p = (p[:, :-2] + 2*p[:, 1:-1] + p[:, 2:]) * .25
    ok = ok[:, :-2] & ok[:, 1:-1] & ok[:, 2:]
    j = _HALF - 1 + _OFFSETS
    middle, left, right = p[:, j], p[:, j-4], p[:, j+4]
    seen = ok[:, j] & ok[:, j-4] & ok[:, j+4]
    rows = seen.sum(axis=0)
    enough = rows >= .4 * len(p)
    if enough.mean() < .7:
        return 0., 0.
    groove = np.abs(middle - .5*(left + right))
    step = .6 * np.abs(left - right)
    profile = (np.minimum(9., np.maximum(groove, step)) * seen).sum(axis=0) / np.maximum(rows, 1)
    background = np.percentile(profile[enough], 25)
    # No evidence where a rail covers the strip.
    profile = np.where(enough, profile, background)
    peak = profile.max()
    cutoff = background + .64*(peak - background)
    weights = np.maximum(profile - cutoff, 0.)
    offset = (weights @ _OFFSETS) / max(weights.sum(), 1e-6)
    return offset / _PITCH, (peak - background) / (background + 1.)


def _median(values):
    """np.median of a flat array without its overhead, which dominates on small patches."""
    half = len(values) // 2
    if len(values) % 2:
        return np.partition(values, half)[half]
    return np.partition(values, (half - 1, half))[half - 1:half + 1].mean()


def _crossing(gray, matrix, index, floor):
    """Offset of the seam crossing near an index, in tiles, or None.

    The same test as seam_detection, but a rail, sticker or car in the patch
    hides only the rows it covers and not the whole crossing. Dotted seams
    use the local shade in each quadrant to account for uneven lighting.
    """
    patch = _patches(gray, matrix, np.float64([index]))[0].astype(np.float32)
    gx, gy = cv2.Sobel(patch, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(patch, cv2.CV_32F, 0, 1) / 8
    if floor is None:
        shade = np.empty_like(patch)
        half = patch.shape[0] // 2
        for rows in (slice(0, half), slice(half, None)):
            for cols in (slice(0, half), slice(half, None)):
                part = patch[rows, cols]
                shade[rows, cols] = _median(part[part > 0]) if (part > 0).any() else 0
        hidden = (np.hypot(gx, gy) > 22) | (np.abs(patch - shade) > 40) | (patch <= 0) | (shade > 215)
    else:
        hidden = (np.hypot(gx, gy) > 22) | (np.abs(patch - floor) > 50) | (patch <= 0)
    usable = cv2.dilate(hidden.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    if usable.mean() < .4:
        return None
    dx, sx = _seam(patch, usable)
    if sx <= .35 or abs(dx) >= .17:
        return None
    dy, sy = _seam(patch.T, usable.T)
    quality = min(sx, sy) * math.sqrt(max(sx, sy))
    if quality > .53 and sy > .35 and abs(dy) < .17:
        return dx, dy, quality
    return None


def _sample(gray, matrix, index, floor):
    """Measure the seam crossing at one index, or return None."""
    x, y = index
    z = x*matrix[2, 0] + y*matrix[2, 1] + matrix[2, 2]
    if abs(z) < 1e-9:
        return None
    matrix = matrix / z if z > 0 else -matrix / abs(z)
    h, w = gray.shape
    grid = np.float64([[x, y]])
    uv = cv2.perspectiveTransform(grid[:, None, :], matrix)[0, 0]
    jac = matrix[:2, :2] - np.outer(uv, matrix[2, :2])
    pitch = np.linalg.svd(jac, compute_uv=False)
    if not (4 < uv[0] < w-4 and 4 < uv[1] < h-4 and pitch[1] > 7 and pitch[0] < 1.2*max(h, w)):
        return None
    try:
        mark = _crossing(gray, matrix, (x, y), floor)
    except cv2.error:
        return None
    if mark is None:
        return None
    pixel = cv2.perspectiveTransform(np.float64([[[x + mark[0], y + mark[1]]]]), matrix)[0, 0]
    if not (0 <= pixel[0] < w and 0 <= pixel[1] < h):
        return None
    return pixel, mark[2]


def _grow(gray, known, floor, budget=600):
    """Add neighbouring crossings while the image supports them."""
    tried = {}
    while len(known) < budget:
        steps = range(-_JUMP, _JUMP + 1)
        frontier = {}
        for i, j in known:
            for a in steps:
                for b in steps:
                    key, gap = (i+a, j+b), max(abs(a), abs(b))
                    if frontier.get(key, _JUMP + 1) > gap:
                        frontier[key] = gap
        added = False
        # Nearest first: a close crossing improves the prediction of a far one.
        for index in sorted(frontier.keys() - known.keys(), key=lambda k: (frontier[k], k)):
            if max(map(abs, index)) > _LIMIT:
                continue
            matrix, support = _local(known, index)
            # Try again only when more neighbours give a better prediction.
            if matrix is None or tried.get(index, 0) >= support:
                continue
            tried[index] = support
            found = _sample(gray, matrix, index, floor)
            if found:
                known[index] = found[0]
                added = True
        if not added:
            break
    return known


def _misfit(known, index):
    """Distance in tiles between a crossing and the prediction of its neighbours."""
    matrix, support = _local(known, index)
    if matrix is None:
        return 0. if support else math.inf
    try:
        back = cv2.perspectiveTransform(np.float64([[known[index]]]), np.linalg.inv(matrix))[0, 0]
    except np.linalg.LinAlgError:
        return 0.
    return float(np.linalg.norm(back - index))


def _prune(known):
    """Remove crossings that their neighbours do not predict."""
    errors = {}
    while len(known) >= 8:
        for index in known:
            if index not in errors:
                errors[index] = _misfit(known, index)
        worst = max(known, key=errors.get)
        if errors[worst] <= .14:
            break
        del known[worst]
        # Only the neighbours used this crossing for their prediction.
        errors = {k: e for k, e in errors.items()
                  if max(abs(k[0]-worst[0]), abs(k[1]-worst[1])) > _REACH}
    return known


def _halves(gray, known, floor):
    """Share of half-tile positions that hold a seam crossing, per axis."""
    counts = np.zeros((2, 2))
    for index in known:
        matrix, _ = _local(known, index)
        if matrix is None:
            continue
        for axis in (0, 1):
            shifted = (index[0] + .5*(axis == 0), index[1] + .5*(axis == 1))
            counts[axis, 1] += 1
            counts[axis, 0] += _sample(gray, matrix, shifted, floor) is not None
    return counts[:, 0] / np.maximum(counts[:, 1], 1), counts[:, 1]


def _whole_tiles(gray, known, floor):
    """Correct a lattice that counts two tiles, or half a tile, as one."""
    for _ in range(3):
        share, tested = _halves(gray, known, floor)
        changed = False
        for axis in (0, 1):
            step = (1, 0) if axis == 0 else (0, 1)
            # How often a crossing has its next neighbour, for comparison.
            usual = np.mean([(i + step[0], j + step[1]) in known for i, j in known])
            if tested[axis] >= 8 and share[axis] > max(.3, .6*usual):
                # Seams between the lattice lines: the real tile is smaller.
                known = {((2*i, j) if axis == 0 else (i, 2*j)): p for (i, j), p in known.items()}
                changed = True
        if not changed:
            break
        known = _prune(_grow(gray, known, floor))
    for axis in (0, 1):
        values = np.array([k[axis] for k in known])
        if len(values) < 8:
            continue
        odd = values % 2 == 1
        rare = int(odd.mean() < .5)
        # Lines of one parity are almost empty: the real tile is larger.
        # A rail edge or a sticker gives a few crossings there, not half of them.
        if (odd == rare).mean() < (.34 if floor is None else .25):
            keep = 1 - rare
            known = {((i - keep)//2, j) if axis == 0 else (i, (j - keep)//2): p
                     for (i, j), p in known.items() if (i, j)[axis] % 2 == keep}
    return known


def _snap(gray, quad):
    """Move a rough tile proposal onto the nearest seams on each side.

    A proposal has good directions but poor spacing. Rectify the floor around
    it and take the seams from edge profiles along both axes.
    """
    cell, span = 40, 6
    seeds = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    matrix = cv2.getPerspectiveTransform(seeds, quad.astype(np.float32)).astype(np.float64)
    low = .5 - span/2
    to_seed = np.float64([[1/cell, 0, low], [0, 1/cell, low], [0, 0, 1]])
    view = matrix @ to_seed
    corners = cv2.perspectiveTransform(np.float64([[[0, 0], [span*cell, 0], [span*cell, span*cell],
                                                    [0, span*cell]]]), view)[0]
    if not np.isfinite(corners).all() or not cv2.isContourConvex(corners.astype(np.float32)):
        return None
    flat = cv2.warpPerspective(gray, view, (span*cell, span*cell),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
    seen = cv2.warpPerspective(np.full(gray.shape, 255, np.uint8), view, (span*cell, span*cell),
                               flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 0
    smooth = cv2.GaussianBlur(flat.astype(np.float32), (0, 0), 1.5)
    edges = []
    for axis in (0, 1):
        step = np.abs(cv2.Scharr(smooth, cv2.CV_32F, 1 - axis, axis)) / 32
        strong = cv2.dilate((step > 7).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        usable = seen & ~strong
        step = np.where(usable, np.minimum(step, 3.), 0)
        # A seam crosses most of the view. Texture and specks do not.
        profile = step.sum(axis=axis) / np.maximum(usable.sum(axis=axis), span*cell/3)
        profile = np.convolve(profile, np.ones(3)/3, 'same')
        level = np.median(profile) + 1.2*(np.percentile(profile, 90) - np.median(profile)) * .5
        peaks = [k for k in range(7, len(profile)-7)
                 if profile[k] > level and profile[k] == profile[k-7:k+8].max()]
        middle = span*cell/2
        before = [k for k in peaks if k <= middle]
        after = [k for k in peaks if k > middle]
        if not before or not after:
            return None
        a, b = before[-1], after[0]
        if not .4*cell < b - a < 2.6*cell:
            return None
        edges.append((a, b))
    (x0, x1), (y0, y1) = edges
    box = np.float64([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])
    return cv2.perspectiveTransform(box, view)[0].astype(np.float32)


def _around(gray, matrix, floor):
    known = {}
    for i in range(-1, 3):
        for j in range(-1, 3):
            found = _sample(gray, matrix, (i, j), floor)
            if found:
                known[(i, j)] = found[0]
    return known


def _codec_blocks(known):
    """True when the crossings are the corners of compression blocks instead of tiles.

    Strong compression draws blocks of 8 or 16 pixels, a perfect lattice at a false scale.
    One in 16 crossings of a floor lies within a pixel of a block corner by chance.
    """
    offset = (np.float64(list(known.values())) + 4) % 8 - 4
    return len(known) > 0 and (np.abs(offset).max(axis=1) < 1).mean() > .3


def _lattice(gray, quad, floor):
    seeds = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    matrix = cv2.getPerspectiveTransform(seeds, quad.astype(np.float32)).astype(np.float64)
    known = _around(gray, matrix, floor)
    # A proposal is only roughly right. Refit it to the seams it leads to.
    for _ in range(3):
        if len(known) < 6:
            break
        src, dst = np.float64(list(known)), np.float64(list(known.values()))
        fitted = cv2.findHomography(src, dst, cv2.RANSAC, 3.)[0]
        if fitted is None or not np.isfinite(fitted).all():
            break
        again = _around(gray, fitted, floor)
        if len(again) <= len(known):
            break
        known = again
    known = _prune(known)
    if len(known) < 4:
        return None
    known = _prune(_grow(gray, known, floor))
    if len(known) < 12:
        return known
    if _codec_blocks(known):
        return None
    known = _whole_tiles(gray, known, floor)
    return None if _codec_blocks(known) else known


def _same(a, b):
    """True when two lattices share most of their crossings."""
    first = np.float64(list(a.values()))
    shared = sum(np.min(np.linalg.norm(first - p, axis=1)) < 4 for p in b.values())
    return shared > .5 * min(len(a), len(b))


def _consistent(known, size):
    """Keep crossings that agree with one floor plane and one lens."""
    keys = list(known)
    uv, xy = np.float64([known[k] for k in keys]), np.float64(keys) * .5
    plane, mask = cv2.findHomography(uv, xy, cv2.RANSAC, .19, maxIters=1200, confidence=.999)
    if plane is None or mask.sum() < 12:
        return {}
    inside = mask.ravel() > 0
    try:
        lens = _lens(size, _solve(uv[inside], xy[inside], size))
        flat = _correct(uv, lens)
        fitted = cv2.findHomography(flat[inside], xy[inside], 0)[0]
        error = _error(flat, xy, fitted)
        # A clear grid can expose outliers well inside the 10 cm limit.
        # Use a robust spread with a 3 cm floor for sampling noise.
        center = np.median(error[inside])
        mad = np.median(np.abs(error[inside] - center))
        cutoff = np.clip(center + 6 * mad, .03, .1)
        keep = error < cutoff
    except (ValueError, cv2.error):
        keep = inside
    return {k: known[k] for k, ok in zip(keys, keep) if ok}


def _rectangle(known):
    """Widest rectangle whose four corners were all measured."""
    best, choice = 0., None
    keys = sorted(known)
    for a in keys:
        for c in keys:
            cols, rows = c[0] - a[0], c[1] - a[1]
            if cols < 1 or rows < 1:
                continue
            b, d = (c[0], a[1]), (a[0], c[1])
            if b not in known or d not in known:
                continue
            quad = np.float32([known[a], known[b], known[c], known[d]])
            if not cv2.isContourConvex(quad):
                continue
            score = cols * rows * math.sqrt(cv2.contourArea(quad)) * math.sqrt(min(cols, rows) / max(cols, rows))
            if score > best:
                best, choice = score, (a, b, c, d)
    return choice


def _oriented(known, corners):
    """Renumber so the rectangle starts at its upper left and runs clockwise."""
    a, b, c, d = corners
    pixels = [np.asarray(known[k]) for k in (a, b, c, d)]
    ring = [a, b, c, d]
    area = sum(p[0]*q[1] - q[0]*p[1] for p, q in zip(pixels, pixels[1:] + pixels[:1]))
    if area < 0:  # counter-clockwise on screen
        ring, pixels = [a, d, c, b], [pixels[0], pixels[3], pixels[2], pixels[1]]
    def rightward(k):
        edge = pixels[(k+1) % 4] - pixels[k]
        return edge[0] / (np.linalg.norm(edge) + 1e-9)
    start = max(range(4), key=rightward)
    ring = ring[start:] + ring[:start]
    origin, right, down = np.array(ring[0]), np.array(ring[1]), np.array(ring[3])
    ex, ey = right - origin, down - origin
    cols, rows = int(abs(ex).sum()), int(abs(ey).sum())
    ex, ey = ex // cols, ey // rows
    renamed = {}
    for key, pixel in known.items():
        delta = np.array(key) - origin
        renamed[(int(delta @ ex), int(delta @ ey))] = pixel
    return renamed, cols, rows


def _spread(known, fixed, limit):
    """Pick well separated crossings so the fit covers the whole floor."""
    keys = [k for k in known if k not in fixed]
    chosen = list(fixed)
    if not keys:
        return chosen
    points = np.float64([known[k] for k in keys])
    distance = np.min(np.linalg.norm(points[:, None] - np.float64([known[k] for k in chosen])[None], axis=2), axis=1)
    while len(chosen) < limit and np.isfinite(distance).any() and distance.max() > 0:
        pick = int(distance.argmax())
        chosen.append(keys[pick])
        distance = np.minimum(distance, np.linalg.norm(points - points[pick], axis=1))
        distance[pick] = -math.inf
    return chosen


def _skew(known, size):
    """cell_skew of a lattice. One through every second corner of a floor also fits a plane."""
    matrix = cv2.findHomography(np.float64(list(known)), np.float64(list(known.values())), cv2.RANSAC, 4.)[0]
    return math.inf if matrix is None else cell_skew(matrix, size)


def _winner(results):
    """A larger lattice can replace a partial match and overlap another candidate."""
    if not results:
        return None
    best = max(results, key=len)
    if len(best) < _ENOUGH:
        return None
    for other in results:
        if other is not best and len(other) > .6 * len(best) and not _same(best, other):
            return None
    return best


def detect_grid(frame, attempts=40, *, dotted=False, cancel=None):
    """Return a tile calibration for a frame, or None when the floor is unclear.

    The result has four clockwise corners of a measured rectangle (`points`),
    its size in tiles (`cols`, `rows`) and up to 96 `tile_points`, each
    [pixel_x, pixel_y, column, row]. The first four tile points are the
    corners. The caller must show the result to the user before it is saved.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if cancel is not None and cancel.is_set():
        return None
    edges, angle, scale = _dotted_seams(gray) if dotted else _weak_edges(gray)
    quads = _proposals(edges, angle, (round(gray.shape[0]*scale), round(gray.shape[1]*scale)))
    if not quads:
        return None
    seeds = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    ranked, places, scored = [], [], []
    for quad in quads:
        if cancel is not None and cancel.is_set():
            return None
        quad = _snap(gray, quad / scale)
        if quad is None or not np.all((quad >= 0) & (quad < gray.shape[::-1])):
            continue
        # Neighbouring proposals often move onto one tile. They share its score, but each still counts.
        same = np.flatnonzero(np.abs(np.float32(places) - quad).max(axis=(1, 2)) < 1) if places else ()
        if len(same):
            hits, floor = scored[same[0]]
            if hits >= 4:
                ranked.append((hits, len(ranked), quad, floor))
            continue
        matrix = cv2.getPerspectiveTransform(seeds, quad)
        try:
            floor = None if dotted else float(np.median(_patches(gray, matrix, seeds)))
        except cv2.error:
            continue
        near = np.float64([[i, j] for i in range(-1, 3) for j in range(-1, 3)])
        hits = sum(_sample(gray, matrix.astype(np.float64), tuple(p), floor) is not None for p in near)
        places.append(quad)
        scored.append((hits, floor))
        if hits >= 4:
            ranked.append((hits, len(ranked), quad, floor))
    ranked.sort(key=lambda r: (-r[0], r[1]))
    results, sizes = [], []
    for _, _, quad, floor in ranked[:attempts]:
        if cancel is not None and cancel.is_set():
            return None
        # A tile inside a lattice that is already grown gives nothing new.
        if any(all(np.min(np.linalg.norm(np.float64(list(r.values())) - p, axis=1)) < 6 for p in quad)
               for r in results):
            continue
        known = _lattice(gray, quad, floor)
        if not known or len(known) < 12 or _skew(known, gray.shape[::-1]) > _SKEW:
            continue
        twin = next((k for k, r in enumerate(results) if _same(known, r)), None)
        if twin is None:
            results.append(known)
        elif len(known) > len(results[twin]):
            results[twin] = known
        sizes.append(len(known))
        best = _winner(results)
        if best and sum(size > .9 * len(best) for size in sizes) >= _AGREE:
            break
    # Compare the final candidates directly. A stronger replacement may
    # account for two earlier fragments that did not overlap each other.
    best = _winner(results)
    if best is None:
        return None
    known = _consistent(best, gray.shape[::-1])
    if len(known) < _ENOUGH:
        return None
    corners = _rectangle(known)
    if corners is None:
        return None
    known, cols, rows = _oriented(known, corners)
    fixed = [(0, 0), (cols, 0), (cols, rows), (0, rows)]
    order = _spread(known, fixed, _MAX_POINTS)
    marks = [[float(known[k][0]), float(known[k][1]), int(k[0]), int(k[1])] for k in order]
    return dict(points=[m[:2] for m in marks[:4]], cols=cols, rows=rows,
                tile_points=marks, found=len(known))
