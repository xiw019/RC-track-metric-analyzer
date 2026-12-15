import unittest

import cv2
import numpy as np

from src.core.grid_detection import detect_grid, stack_frames
from src.core.tile_fit import fit_tiles

PITCH = 64


def floor(columns=14, rows=10, seed=3, rails=False, plain=False):
    """Dark foam tiles of slightly different shades, seen from straight above."""
    rng = np.random.default_rng(seed)
    shade = np.full((rows, columns), 60.) if plain else rng.uniform(42, 78, (rows, columns))
    image = np.kron(shade, np.ones((PITCH, PITCH)))
    image += rng.normal(0, 1.2, image.shape)
    image = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if rails:
        cv2.line(image, (40, 150), (columns*PITCH - 60, 210), (190, 190, 190), 9)
        cv2.line(image, (300, 30), (340, rows*PITCH - 30), (150, 120, 235), 9)
        # A start box sticker has a much finer pattern than the tiles.
        for i in range(8):
            for j in range(3):
                if (i + j) % 2:
                    cv2.rectangle(image, (500 + 9*i, 400 + 9*j), (508 + 9*i, 408 + 9*j), (230, 230, 230), -1)
    return image


def mats(columns=14, rows=10, seed=5):
    """Interlocking mats: two shades in blocks, joints as rows of dark dots, window light from one side."""
    rng = np.random.default_rng(seed)
    blocks = np.where(rng.random((rows//2 + 1, columns//2 + 1)) < .5, 55., 85.)
    image = np.kron(blocks.repeat(2, 0).repeat(2, 1)[:rows, :columns], np.ones((PITCH, PITCH)))
    for k in range(1, columns):
        for y in range(4, rows*PITCH, 9):
            cv2.circle(image, (k*PITCH + (1 if (y//9) % 2 else -1), y), 2, 25., -1)
    for k in range(1, rows):
        for x in range(4, columns*PITCH, 9):
            cv2.circle(image, (x, k*PITCH + (1 if (x//9) % 2 else -1)), 2, 25., -1)
    image *= np.linspace(.7, 2.2, columns*PITCH)[None, :]
    image += rng.normal(0, 1.2, image.shape)
    return cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def thick_rails(image):
    """Raised track borders, gray and red, about 12 cm wide, with a wide red corner."""
    h, w = image.shape[:2]
    cv2.line(image, (30, 3*PITCH + 20), (w - 40, 3*PITCH + 50), (200, 200, 200), 16)
    cv2.line(image, (5*PITCH + 10, 20), (5*PITCH + 40, h - 20), (140, 110, 235), 16)
    cv2.ellipse(image, (9*PITCH, 6*PITCH), (2*PITCH, 2*PITCH), 0, 0, 200, (140, 110, 235), 20)
    return image


def camera(image, k=0.):
    """Oblique view with optional barrel distortion. Returns the view and a map back to the floor."""
    h, w = image.shape[:2]
    size = (960, 600)
    plane = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[250, 60], [800, 110], [930, 560], [40, 480]]))
    view = cv2.warpPerspective(image, plane, size, borderValue=(150, 170, 190))
    K = np.float64([[480, 0, 479.5], [0, 480, 299.5], [0, 0, 1]])
    D = np.float64([k, 0, 0, 0, 0])
    if k:
        # For each distorted output pixel, look up the ideal pixel it shows.
        grid = np.stack(np.meshgrid(np.arange(size[0]), np.arange(size[1])), -1).reshape(-1, 1, 2).astype(np.float64)
        ideal = cv2.undistortPoints(grid, K, D, P=K).reshape(size[1], size[0], 2).astype(np.float32)
        view = cv2.remap(view, ideal, None, cv2.INTER_LINEAR, borderValue=(150, 170, 190))

    def to_floor(pixels):
        pixels = np.float64(pixels).reshape(-1, 1, 2)
        if k:
            pixels = cv2.undistortPoints(pixels, K, D, P=K)
        return cv2.perspectiveTransform(pixels, np.linalg.inv(plane))[:, 0] / PITCH
    return cv2.GaussianBlur(view, (0, 0), .8), to_floor


class GridDetectionTests(unittest.TestCase):
    def check(self, found, to_floor, least):
        self.assertIsNotNone(found)
        marks = np.float64(found['tile_points'])
        self.assertGreaterEqual(len(marks), least)
        self.assertLessEqual(len(marks), 96)
        cols, rows = found['cols'], found['rows']
        # The saved calibration needs four measured corners, clockwise from the upper left.
        np.testing.assert_array_equal(marks[:4, 2:], [[0, 0], [cols, 0], [cols, rows], [0, rows]])
        np.testing.assert_array_equal(marks[:4, :2], found['points'])
        corners = marks[:4, :2]
        a, b = np.roll(corners, -1, 0) - corners, np.roll(corners, -2, 0) - np.roll(corners, -1, 0)
        turn = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
        self.assertTrue(np.all(turn > 0))
        self.assertGreater(corners[1, 0], corners[0, 0])
        self.assertEqual(len({tuple(m) for m in marks[:, 2:]}), len(marks))
        # Every mark is on a real crossing, and one index step is one tile, not two or a half.
        true = to_floor(marks[:, :2])
        np.testing.assert_allclose(true, np.rint(true), atol=.08)
        design = np.column_stack((marks[:, 2:], np.ones(len(marks))))
        step = np.linalg.lstsq(design, np.rint(true), rcond=None)[0][:2]
        np.testing.assert_allclose(np.abs(step).sum(axis=0), 1, atol=1e-6)
        np.testing.assert_allclose(np.abs(step).sum(axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(design @ np.linalg.lstsq(design, np.rint(true), rcond=None)[0],
                                   np.rint(true), atol=1e-6)

    def test_mats_with_dotted_joints_under_uneven_light(self):
        view, to_floor = camera(mats())
        self.check(detect_grid(view), to_floor, least=30)

    def test_thick_gray_and_red_rails_hide_crossings_but_add_none(self):
        for name, image in (('foam', floor()), ('mats', mats())):
            with self.subTest(name):
                view, to_floor = camera(thick_rails(image))
                self.check(detect_grid(view), to_floor, least=30)

    def test_oblique_floor_needs_no_seed(self):
        view, to_floor = camera(floor())
        found = detect_grid(view)
        self.check(found, to_floor, 40)
        self.assertLess(fit_tiles(found['tile_points'], (960, 600))[2]['rms_cm'], 1.5)

    def test_lens_distortion_does_not_break_the_lattice(self):
        view, to_floor = camera(floor(seed=5), k=-.12)
        found = detect_grid(view)
        self.check(found, to_floor, 40)
        fit = fit_tiles(found['tile_points'], (960, 600))[2]
        self.assertEqual(fit['method'], 'radial')
        self.assertLess(fit['rms_cm'], 1.5)

    def test_rails_and_a_start_sticker_hide_but_do_not_mislead(self):
        view, to_floor = camera(floor(seed=7, rails=True))
        self.check(detect_grid(view), to_floor, 30)

    def test_two_by_two_blocks_of_one_shade_are_not_one_tile(self):
        image = floor(seed=11)
        # Some neighbours share a shade, so their seam is invisible.
        image[2*PITCH:4*PITCH, 2*PITCH:6*PITCH] = 55
        image[6*PITCH:8*PITCH, 8*PITCH:10*PITCH] = 66
        view, to_floor = camera(image)
        self.check(detect_grid(view), to_floor, 30)

    def test_no_grid_on_a_plain_floor_or_noise(self):
        self.assertIsNone(detect_grid(camera(floor(plain=True))[0]))
        noise = np.random.default_rng(1).integers(0, 255, (360, 480, 3), dtype=np.uint8)
        self.assertIsNone(detect_grid(noise))
        self.assertIsNone(detect_grid(np.zeros((90, 120, 3), np.uint8)))


class StackFramesTests(unittest.TestCase):
    def test_moving_car_disappears_and_camera_shake_is_removed(self):
        view, _ = camera(floor())
        frames = []
        for n in range(7):
            shift = np.float64([[1, 0, 2*n - 6], [0, 1, 6 - 2*n]]) if n else np.float64([[1, 0, 0], [0, 1, 0]])
            frame = cv2.warpAffine(view, shift, (960, 600), borderMode=cv2.BORDER_REPLICATE)
            if n:
                cv2.rectangle(frame, (300 + 40*n, 300), (330 + 40*n, 320), (40, 220, 240), -1)
            frames.append(frame)
        stacked = stack_frames(frames)
        inner = (slice(40, -40), slice(40, -40))
        self.assertLess(np.abs(stacked[inner].astype(int) - view[inner]).mean(), 2.)
        self.assertLess(np.abs(stacked[300:320, 340:600].astype(int) - view[300:320, 340:600]).max(), 60)

    def test_unrelated_frames_are_ignored(self):
        view, _ = camera(floor())
        other = np.random.default_rng(2).integers(0, 255, view.shape, dtype=np.uint8)
        np.testing.assert_array_equal(stack_frames([view, other, other]), view)


if __name__ == '__main__':
    unittest.main()
