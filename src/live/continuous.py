"""Automatic practice on one input. Only the receiver thread writes timing."""

import logging

import cv2
import numpy as np

from .clips import Clips
from .discovery import Discovery
from .practice import Practice

log = logging.getLogger(__name__)


class Continuous:
    def __init__(self, store, policy, *, camera=None):
        self.store = store
        self.camera = camera
        self.clips = Clips(store, policy)
        self.marks = None       # (area, finish), where finish is None until a line exists
        self.default = False    # the system chose the finish
        self._drawn = None
        self.selected_only = False
        self.engine = None
        self.detector = None
        self.last = None
        self.timing = ([], 0)
        self.exits = ()
        self._photo_scores = {}
        self.failed = False
        self.warning = ''

    @property
    def board(self):
        return self.timing[0]

    @property
    def identifying(self) -> int:
        return self.timing[1]

    def arm(self, area, finish, projection=None, *, default=False):
        """Start timing. Without a finish the engine chooses one once a car closed a circuit."""
        polygon = np.float32(area)
        if (self.marks or len(area) < 3 or cv2.contourArea(polygon) < 1
                or finish and not self._crosses(polygon, finish)):
            raise ValueError('Confirm the track area and finish line before starting.')
        self.store.projection = projection
        self.selected_only = self.store.scope == 'selected'
        self.default, self._drawn = default, None
        self.marks = (area, finish or None)

    @staticmethod
    def _crosses(polygon, finish):
        return len(finish) == 2 and any(cv2.pointPolygonTest(polygon, tuple(point), False) >= 0
                                        for point in np.linspace(*finish, num=21))

    def draw(self, finish):
        """The driver's line replaces a default on the next frame. Only the receiver thread writes timing."""
        area, current = self.marks
        if current and not self.default:
            raise ValueError('End automatic timing before changing the track.')
        if not self._crosses(np.float32(area), finish):
            raise ValueError('Confirm the track area and finish line before starting.')
        self._drawn = finish

    def frame(self, at, image, jpeg, *, obscured=False):
        if not self.marks or self.failed:
            return
        if obscured:
            self.timing = ([], 0)
            if self.engine:
                self._video(at, jpeg)
            return
        if self.last is not None:
            if at == self.last:
                return
            if at < self.last or at - self.last > 2:
                self.disconnect('gap')
        if not self.engine:
            self.detector = Discovery(self.marks[0])
            self.store.start_stream()
            self.engine = Practice(self.store, self.marks[1], selected_only=self.selected_only,
                                   on_depart=self._departed)
        self.last = at
        drawn, self._drawn = self._drawn, None
        if drawn:
            self.engine.place(drawn)
        observations = self.detector.detect(image)
        board = self.engine.step(at, observations)
        if self.engine.finish is not self.marks[1]:
            # A later engine of this Run keeps the line.
            self.marks = (self.marks[0], self.engine.finish)
            self.default = self.engine.default
        # The status reader must never pair two different frames.
        self.timing = (board, self.engine.identifying)
        if self.clips.policy != 'data':
            self._photos(at, image, observations)
        self._video(at, jpeg)

    def _departed(self, records):
        # Keep only published summaries across reconnects, not the Stints or their images.
        recent = tuple(dict(id=s.vehicle, count=s.count, review=s.review) for s in records)
        self.exits = (recent + self.exits)[:3]

    def _photos(self, at, image, observations):
        # Keep one bounded crop per Stint, sampling sharpness at most five times per second.
        live = {record.id for record in self.engine.stints.values()}
        self._photo_scores = {k: v for k, v in self._photo_scores.items() if k in live}
        for record in self.engine.stints.values():
            track = record.track
            if track.seen != at or track.uncertain:
                continue
            obs = track.observation
            x, y, w, h = obs.box
            best, last = self._photo_scores.get(record.id, (0, at - 1))
            if at - last < .2:
                continue
            if any(other is not obs and abs(other.center[0] - obs.center[0]) < (w + other.box[2])/2 + 3
                   and abs(other.center[1] - obs.center[1]) < (h + other.box[3])/2 + 3
                   for other in observations):
                continue
            crop = image[max(0, y-3):y+h+3, max(0, x-3):x+w+3]
            if crop.size:
                self._photo_scores[record.id] = best, at
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                sharpness = cv2.Laplacian(gray, cv2.CV_32F).std()
                score = min(1., (w * h / 600) ** .5) * (10 + sharpness)
                if score <= best * 1.15:
                    continue
                ok, data = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if ok:
                    self.store.capture_photo(record.id, data.tobytes(), at, self.camera)
                    self._photo_scores[record.id] = score, at

    def _video(self, at, jpeg):
        try:
            # Activity clips pause while the track is empty.
            active = self.clips.policy == 'continuous' or self.engine.stints
            self.clips.frame(at, jpeg, self.store.run.id if active else None)
        except Exception:
            self._video_failure()

    def _video_failure(self):
        log.exception('Practice video stopped')
        self.warning = 'Video saving failed. Timing continues without video. Check storage.'
        self.clips.policy = 'data'
        try:
            self.clips.close()
        except Exception:
            log.exception('Closing failed video')

    def disconnect(self, reason):
        try:
            if self.engine:
                self.engine.close(reason)
        finally:
            try:
                self.store.stop_stream()
            finally:
                self._close_clips()

    def _close_clips(self):
        self.timing = ([], 0)
        self.engine = self.detector = self.last = None
        self.clips.lead.clear()
        try:
            self.clips.close()
        except Exception:
            self._video_failure()
