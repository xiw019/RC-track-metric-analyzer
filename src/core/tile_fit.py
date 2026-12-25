"""Fit a track plane using ground seams as a measured, sparse square grid.

A single view cannot identify the full camera intrinsics. Hold the center fixed
and normalize radius by half the long side. Only add a residual radial term
if it improves predictions for withheld intersections. The coefficient is
specific to this normalization, recording, crop and stabilization mode.
"""
from __future__ import annotations
from functools import lru_cache
import json
import math

import cv2
import numpy as np


def _lens(size, k):
    w,h = size
    f = max(w,h) / 2
    return dict(K=[[f,0.,(w-1)/2],[0.,f,(h-1)/2],[0.,0.,1.]],
                D=[float(k),0.,0.,0.,0.], width=w, height=h)


def _correct(uv, lens):
    if lens is None:
        return uv
    K, D = np.float64(lens['K']), np.float64(lens['D'])
    return cv2.undistortPoints(np.ascontiguousarray(uv[:,None,:]), K, D, P=K)[:,0]


def _project(uv, H):
    p = uv @ H[:2,:2].T + H[:2,2]
    z = uv @ H[2,:2] + H[2,2]
    if min(abs(z)) < 1e-7 or z.min()*z.max() <= 0:
        raise ValueError("Check your tile coordinates. The fitted horizon crosses the track.")
    return p / z[:,None]


def _fit(uv, xy):
    H = cv2.findHomography(uv, xy, 0)[0]
    if H is None or not np.isfinite(H).all():
        raise ValueError('The floor points do not define a plane. Use a wider area of the track.')
    return H


def _error(uv, xy, H):
    return np.linalg.norm(_project(uv,H) - xy,axis=1)


def _solve(uv, xy, size):
    # Golden-section search over residual distortion in processed footage.
    # Wide action cameras need about -.08. The mapping stays monotonic through
    # the corners of a 16:9 frame down to -.25.
    def cost(k):
        corrected = _correct(uv, _lens(size, k))
        err = _error(corrected,xy,_fit(corrected,xy))
        return np.mean(err**2)
    a,b = -.15, .105
    ratio = (math.sqrt(5)-1)/2
    l,r = b-ratio*(b-a),a+ratio*(b-a)
    cl,cr = cost(l),cost(r)
    for _ in range(14):
        if cl < cr:
            b,r,cr = r,l,cl
            l = b-ratio*(b-a)
            cl = cost(l)
        else:
            a,l,cl = l,r,cr
            r = a+ratio*(b-a)
            cr = cost(r)
    return (l+r)/2


def fit_tiles(points, size, lens=None):
    # Repeated result, export and preview requests all share the same fit.
    return _calibrate(tuple(tuple(row) for row in points), tuple(size),
                      json.dumps(lens,sort_keys=True) if lens else None)


def _check(uv, xy, size):
    w,h = size
    if not np.all((uv >= 0) & (uv < (w,h))):
        raise ValueError("Every seam must be inside the reference frame.")
    if len(np.unique(xy,axis=0)) != len(xy):
        raise ValueError("Each intersection needs a unique column and row.")
    if (np.ptp(xy,axis=0).min() < 1.5 or min(len(np.unique(axis)) for axis in xy.T) < 3
            or cv2.contourArea(cv2.convexHull(uv.astype('float32'))) < .02*w*h
            or cv2.contourArea(cv2.convexHull(xy.astype('float32'))) < 1.5):
        raise ValueError("Spread the points across the track, at least three tiles in each direction.")


@lru_cache(maxsize=24)
def _calibrate(points, size, lens_json):
    if not 12 <= len(points) <= 96:
        raise ValueError("Mark 12 to 96 tile intersections.")
    data = np.asarray(points,np.float64)
    if not np.isfinite(data).all() or data.shape != (len(points),4):
        raise ValueError("Check the tile coordinates.")
    lens = json.loads(lens_json) if lens_json else None
    uv, raw_ij = data[:,:2].copy(), data[:,2:]
    if np.max(abs(raw_ij)) > 1000 or not np.array_equal(np.rint(raw_ij),raw_ij):
        raise ValueError("Tile columns and rows must be whole numbers between -1000 and 1000.")
    xy = .5 * raw_ij
    _check(uv,xy,size)

    # Reject a grossly misnumbered tile by consensus, not subpixel residual.
    initial = _correct(uv,lens)
    H, _ = cv2.findHomography(initial,xy,cv2.RANSAC,.15,maxIters=1200,confidence=.999)
    if H is None:
        raise ValueError("No consistent grid found. Check the tile numbers.")
    inliers = _error(initial,xy,H) < .19
    if lens is None and inliers.sum() >= 12:
        # Lens distortion moves good seams near the frame edge off a flat plane.
        # Count them again after a radial correction before any are rejected.
        try:
            curved = _correct(uv,_lens(size,_solve(uv[inliers],xy[inliers],size)))
            wider = _error(curved,xy,_fit(curved[inliers],xy[inliers])) < .19
            if wider.sum() > inliers.sum():
                inliers = wider
        except ValueError:
            pass
    if inliers.sum() < max(12, .8*len(uv)):
        raise ValueError("Too many seams disagree. Check the row and column numbers and add more points.")
    uv,xy = uv[inliers],xy[inliers]
    _check(uv,xy,size)

    # Compare independently refitted models with one point removed per fold.
    # This is a diagnostic on the accepted grid, not a camera accuracy claim.
    plain, radial, coeffs = [],[],[]
    for i in range(len(uv)):
        train = np.arange(len(uv)) != i
        u, x = uv[train], xy[train]
        test, target = uv[i:i+1],xy[i:i+1]
        plain.append(_error(_correct(test,lens),target,_fit(_correct(u,lens),x))[0])
        if lens is None:
            k = _solve(u,x,size)
            trial = _lens(size,k)
            coeffs.append(k)
            radial.append(_error(_correct(test,trial),target,_fit(_correct(u,trial),x))[0])
    def rms(errors):
        return float(np.sqrt(np.mean(np.square(errors))))
    base = rms(plain)
    trial = rms(radial) if radial else None
    selected = base
    method = 'board' if lens else 'grid'
    k1 = None
    if (trial is not None and trial < min(base*.95,base-.0015)
            and np.median(radial) < np.median(plain)
            and np.std(coeffs) < .45 * abs(np.mean(coeffs))):
        k = _solve(uv,xy,size)
        if -.149 < k < .104:
            k1, selected, method = float(k), trial, 'radial'
            lens = _lens(size,k1)
    if not math.isfinite(selected) or selected > .15:
        raise ValueError("The grid is unreliable. Check the corner positions and tile counts.")
    matrix = _fit(_correct(uv,lens),xy)
    info = dict(method=method,points=len(points),used=len(uv),k1=k1,
                rejected=np.flatnonzero(~inliers).tolist(),
                rms_cm=round(selected*100,3),flat_rms_cm=round(base*100,3),
                radial_rms_cm=None if trial is None else round(trial*100,3))
    return matrix, lens, info


def cell_skew(matrix, size):
    """How far floor cells are from squares for the focal length that suits them best.

    matrix maps cells to pixels. A camera with square pixels and its centre in the middle of
    the picture sees squares in few ways, so slanted or oblong cells stand out. A picture
    that was cropped on one side by more than a tenth stands out too.
    """
    axes = matrix[:, :2] - np.outer((size[0] / 2, size[1] / 2, 0), matrix[2, :2])
    focal = np.geomspace(.4, 4, 60) * max(size)
    # The two cell axes in camera coordinates, one row per focal length.
    u, v = (np.stack((x / focal, y / focal, np.full(60, z)), 1) for x, y, z in axes.T)
    length, width = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    slant = np.abs((u * v).sum(axis=1)) / (length * width)
    return float(np.maximum(slant, np.abs(np.log(length / width))).min())


def camera_pixels(xy, inverse, correction):
    """Map floor positions to distorted pixels on the original reference frame."""
    pixels = _project(np.asarray(xy, np.float64), inverse)
    if correction is not None:
        K, D = np.float64(correction['K']), np.float64(correction['D'])
        rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(K).T
        pixels = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)[0][:, 0]
    if not np.isfinite(pixels).all():
        raise ValueError("Could not project these points back onto the camera.")
    return pixels


def inspect_tiles(points, size, reference=0, lens=None, shape=None):
    """Render the saved fit back onto the original, distorted camera image."""
    matrix, correction, info = fit_tiles(points, size, lens)
    marks = np.float64(points)
    measured = _correct(marks[:, :2], correction)
    expected = marks[:, 2:] * .5
    residual = 100 * _error(measured, expected, matrix)
    inverse = np.linalg.inv(matrix)

    def camera(xy):
        return camera_pixels(xy, inverse, correction).round(3).tolist()

    inliers = np.delete(marks[:, 2:], info['rejected'], axis=0).astype(int)
    low, high = (np.zeros(2, int), np.asarray(shape, int)) if shape else (
        inliers.min(axis=0), inliers.max(axis=0))
    lines = []
    # Sample the lines before lens distortion. Straight floor seams can be
    # curved in sensor coordinates. Keep large or unusually shaped grids bounded.
    for axis in (0, 1):
        along = 1 - axis
        interval = max(1, math.ceil((high[axis] - low[axis]) / 80))
        steps = int(np.clip(5 * (high[along] - low[along]), 12, 120))
        coords = np.empty((steps + 1, 2))
        coords[:, along] = np.linspace(low[along], high[along], steps + 1)
        for index in range(low[axis], high[axis] + 1, interval):
            coords[:, axis] = index
            try:
                line = camera(coords * .5)
            except ValueError:
                continue  # Outside the visible plane beyond the vanishing line.
            if np.max(np.abs(line)) <= 8 * max(size):
                lines.append(line)
    return dict(reference=reference, points=points, projected=camera(expected),
                error_cm=residual.round(3).tolist(), lines=lines,
                fit=info, rejected=info['rejected'])
