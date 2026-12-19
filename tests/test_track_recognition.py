"""Frozen metric controls and separate generated appearance cases."""

import unittest

import cv2
import numpy as np

from experiments.track_benchmark import CASES, OUTER, ISLAND
from src.core.track_features import compare, fingerprint, rank, visual_match


def rotated(points, angle):
    a = np.deg2rad(angle)
    matrix = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return (np.asarray(points) @ matrix + [1.5, 2.5]).tolist()


def texture(seed=19):
    image = np.full((450, 660, 3), 42, np.uint8)
    rng = np.random.default_rng(seed)
    for x, y, radius in rng.integers([30, 30, 3], [625, 420, 18], (110, 3)):
        cv2.circle(image, (x, y), radius, (80, 170, 240), 3)
    return image


class RecognitionTests(unittest.TestCase):
    def test_metric_controls_and_cyclic_order(self):
        for item in CASES:
            with self.subTest(case=item.name):
                target = dict(outer=OUTER, holes=() if item.name == 'plain' else [ISLAND])
                query = dict(outer=item.outline, holes=item.holes)
                self.assertEqual(compare(query, target).status, item.expected)
        for angle in (0, 90, 180, 270, 36):
            points = rotated(OUTER, angle)
            target = dict(outer=points[1:]+points[:1], holes=[rotated(ISLAND[::-1], angle)])
            query = dict(outer=OUTER, holes=[ISLAND])
            m = compare(query, target)
            self.assertEqual(m.status, 'review')
            self.assertAlmostEqual(m.pose.alignment.scale_ratio, 1)
            np.testing.assert_allclose(m.pose.alignment.project(OUTER[0]), points[0], atol=1e-8)
            self.assertEqual(rank(query, {'a': target, 'b': target})[0], 'ambiguous')
            self.assertEqual(rank(query, {'a': target, 'b': {}})[1][0][0], 'a')

    def test_partial_rotated_view_and_distractors(self):
        image = texture()
        target = fingerprint(image, 100)
        cut = cv2.rotate(image[50:400, 40:580], cv2.ROTATE_90_CLOCKWISE)
        query = fingerprint(cut, 100)
        match = visual_match(query, target)
        self.assertEqual(match.status, 'review')
        np.testing.assert_allclose(match.pose.alignment.project((1., 2.)), [2.4, 2.99], atol=.04)
        self.assertFalse(visual_match(query, fingerprint(texture(91), 100)).pose)
        self.assertFalse(visual_match(query, fingerprint(cv2.flip(image, 1), 100)).pose)
        self.assertFalse(visual_match(query, fingerprint(image, 50)).pose)
        self.assertIsNone(fingerprint(np.zeros_like(image), 100))
        self.assertFalse(visual_match(query, dict(target, version='old')).pose)

    def test_changed_island_is_not_resolved_by_background(self):
        features = fingerprint(texture(), 100)
        target = dict(outer=OUTER, holes=[ISLAND], features=features)
        changed = dict(target, holes=CASES[2].holes)
        self.assertEqual(compare(changed, target).status, 'conflict')
