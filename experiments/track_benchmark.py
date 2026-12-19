"""Frozen evaluation inputs. Keep camera pictures and ground labels outside Git."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Case:
    name: str
    outline: tuple
    holes: tuple
    expected: str


OUTER = ((0, 0), (7, 0), (7, 4), (0, 4))
ISLAND = ((1, 1), (2, 1), (2, 2), (1, 2))
ELBOW = ((0, 0), (7, 0), (7, 2), (5, 2), (5, 4), (0, 4))
CASES = (
    Case('same', OUTER, (ISLAND,), 'review'),
    Case('plain', OUTER, (), 'ambiguous'),
    Case('moved island', OUTER, (tuple((x+.5, y) for x, y in ISLAND),), 'unknown'),
    Case('different', ELBOW, (ISLAND,), 'unknown'),
    Case('partial', ELBOW[:3], (), 'unknown'),
    Case('mirrored', OUTER, (tuple((7-x, y) for x, y in ISLAND),), 'unknown'),
    Case('wrong scale', tuple((1.15*x, 1.15*y) for x, y in OUTER), (ISLAND,), 'unknown'),
)


def read_pair(folder: Path, labels: Path):
    data = json.loads(labels.read_text(encoding='utf8'))
    checks = np.float64(data['checkpoints'])
    if checks.ndim != 3 or checks.shape[1:] != (2, 2) or len(checks) < 4:
        raise ValueError('Supply at least four separate camera correspondences.')
    views = []
    for i, role in enumerate(('query', 'reference')):
        key = data[role]
        meta = json.loads((folder / (key+'.json')).read_text(encoding='utf8'))
        image = cv2.imdecode(np.fromfile(folder / (key+'.jpg'), np.uint8), cv2.IMREAD_COLOR)
        if image.shape[:2] != (meta['height'], meta['width']):
            raise ValueError('Check the rectified image dimensions.')
        points = checks[:, i] * image.shape[1] / data['preview_width']
        checks[:, i] = points / meta['ppm'] + meta['maskOrigin']
        views.append((image, meta['ppm'], meta['maskOrigin']))
    return views, checks


def statistics(alignment, checks):
    errors = np.array([np.linalg.norm(alignment.project(a)-b) for a, b in checks]) * 1000
    return dict(count=len(errors), median_mm=round(float(np.median(errors)), 2),
                p95_mm=round(float(np.percentile(errors, 95)), 2),
                max_mm=round(float(errors.max()), 2))
