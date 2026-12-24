"""Learn a small identity model from the cars selected in one recording.

The labels are selection indices, never detection order. Keep the seed and a
bounded gallery per car. No images, features or fitted weights leave the run.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PHOTO_DESCRIPTOR_VERSION = 'photo-v1'


def _unit(x):
    return x / max(1e-8, float(np.linalg.norm(x)))


def describe_box(image, gain, box):
    """Extract a view using the current frame's track background."""
    x, y, w, h = box
    roi = np.s_[max(0, y):y+h, max(0, x):x+w]
    return describe(image[roi], gain[roi] > 20)


def describe_photo(image):
    """Use a padded photo when the original track background is unavailable."""
    if image is None or min(image.shape[:2]) < 8:
        return None
    # The capture path pads the detection by three pixels on each side.
    body = image[2:-2, 2:-2]
    # Estimate track colour from the border. A loose detection often contains
    # more asphalt than bodywork, especially at an oblique heading.
    edge = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    delta = np.linalg.norm(body.astype(np.float32) - np.median(edge, axis=0), axis=2)
    _, mask = cv2.threshold(np.minimum(255, delta).astype(np.uint8), 0, 1,
                            cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return describe(body, mask > 0)


def describe(patch: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    """Pool paint and markings in body coordinates, independent of travel direction."""
    # Suppress background inside loose manual boxes. Keep dark windows and
    # coloured decals even if a bright body triggered the motion detector.
    if foreground.sum() < max(5, .04 * foreground.size):
        foreground = np.ones_like(foreground)
    y, x = np.nonzero(foreground)
    pixels = patch[y, x].astype(np.float32) / 255
    # Soft colour bins avoid discontinuities from hue wrap and white paint.
    rgb = pixels * 4
    # A channel at 255 sits on bin 4: give it all of the upper corner of bin 3.
    low = np.minimum(rgb.astype(np.int32), 3)
    part = rgb - low
    # All eight corners of the trilinear kernel: the corner weights are the
    # outer product of the weights along the three channels.
    w = np.stack([1 - part, part], axis=2)                       # pixel, channel, corner
    weights = (w[:, 0, :, None, None] * w[:, 1, None, :, None] * w[:, 2, None, None, :]).reshape(-1, 8)
    bins = (low @ _STRIDES)[:, None] + _OFFSETS
    hist = np.bincount(bins.ravel(), weights.ravel(), minlength=125).astype(np.float32)

    # The major axis has an arbitrary sign. Pool a view and its half turn,
    # keeping both the symmetric appearance and asymmetry of the paint.
    xy = np.column_stack([x, y]).astype(np.float32)
    xy -= xy.mean(axis=0)
    _, axes = np.linalg.eigh(xy.T @ xy)
    uv = xy @ axes
    half = np.maximum(1., 2 * uv.std(axis=0))
    col, row = np.clip((uv / half + 1) * [2, 4], [0, 0], [3, 7]).astype(np.int32).T
    idx = row * 4 + col
    counts = np.bincount(idx, minlength=32)
    grid = np.stack([np.bincount(idx, v, minlength=32) for v in pixels.T], axis=1)
    grid /= np.maximum(1, counts[:, None])
    colour = grid - grid.mean(axis=1, keepdims=True)
    # Give saturated markings enough weight on predominantly white cars.
    paint = np.hstack([grid, 2 * colour])
    pattern = np.concatenate([(paint + paint[::-1]).ravel(), np.abs(paint - paint[::-1]).ravel()])
    return _unit(np.concatenate([_unit(np.sqrt(hist)), .85 * _unit(pattern)])).astype(np.float32)


_CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T.astype(np.int32)
_STRIDES = np.array([25, 5, 1], dtype=np.int32)
_OFFSETS = _CORNERS @ _STRIDES
_MIN_SIMILARITY = .83
_MIN_MARGIN = .25


@dataclass(frozen=True)
class Comparison:
    similarity: np.ndarray
    margin: np.ndarray

    def distinct(self, i):
        return self.similarity[i] >= _MIN_SIMILARITY and self.margin[i] >= _MIN_MARGIN

    def supports(self, i):
        """A familiar view can support a short return even if two cars look alike."""
        return self.similarity[i] >= _MIN_SIMILARITY or self.margin[i] >= _MIN_MARGIN


class IdentityGallery:
    """Regularized kernel regression from appearance to one coordinate per car.

    The learned scores distinguish similar cars in the current roster. A
    separate nearest view check rejects objects unlike *any* selected car.
    """
    def __init__(self, seeds):
        self.views = [[seed] for seed in seeds]
        self._dirty = True

    @classmethod
    def from_labels(cls, groups):
        """Use all human-confirmed views, including difficult angles rejected by learn()."""
        model = cls([group[0] for group in groups])
        model.views = [list(group) for group in groups]
        model._fit()
        return model

    def _fit(self):
        bank = np.vstack([v for group in self.views for v in group])
        labels = np.repeat(np.arange(len(self.views)), [len(group) for group in self.views])
        targets = np.eye(len(self.views))[labels]
        kernel = (bank @ bank.T) ** 3
        # Balance classes as some vehicles offer more usable angles than others.
        ridge = .08 * np.sqrt(np.bincount(labels)[labels])
        self.weights = np.linalg.solve(kernel + np.diag(ridge), targets)
        self.bank = bank
        self.starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
        self._dirty = False

    def compare(self, vector: np.ndarray) -> Comparison:
        if self._dirty:
            self._fit()
        similarity = np.clip(self.bank @ vector, 0., 1.)
        scores = (similarity ** 3) @ self.weights
        best = int(scores.argmax())
        margin = scores - scores[best]
        if len(scores) > 1:
            margin[best] = scores[best] - np.partition(scores, -2)[-2]
        return Comparison(np.maximum.reduceat(similarity, self.starts), margin)

    def learn(self, i, vector, match):
        # Never train on a candidate, a close call or an outlier. Drop the
        # oldest secondary view when full, preserving the original selection.
        if not match.distinct(i) or match.similarity[i] > .985:
            return
        views = self.views[i]
        if len(views) >= 8:
            del views[1]
        views.append(vector)
        self._dirty = True
