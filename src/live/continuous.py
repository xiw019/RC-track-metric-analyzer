"""Automatic practice on one input. Only the receiver thread writes timing."""

import logging

import cv2
import numpy as np

from .clips import Clips
from .discovery import Discovery
from .practice import Practice

log = logging.getLogger(__name__)


class Continuous:
    def __init__(self, store, policy):
        self.store = store
        self.clips = Clips(store, policy)
        self.marks = None
        self.armed_once = False
        self.selected_only = False
        self.engine = None
        self.detector = None
        self.last = None
        self.board = []
        self.failed = False
        self.warning = ''

    def arm(self, area, finish, *, selected_only=False, projection=None):
        if self.marks or len(finish) != 2 or len(area) < 3:
            raise ValueError('Confirm the track area and finish line before starting.')
        polygon = np.float32(area)
        if (cv2.contourArea(polygon) < 1
                or all(cv2.pointPolygonTest(polygon, tuple(point), False) < 0
                       for point in np.linspace(*finish, num=21))):
            raise ValueError('Confirm the track area and finish line before starting.')
        if self.store.scope in ('all', 'selected'):
            selected_only = self.store.scope == 'selected'
            self.store.projection = projection
        self.selected_only = selected_only
        self.marks = (area, finish)
        self.armed_once = True

    def frame(self, at, image, jpeg, *, obscured=False):
        if self.failed:
            return
        if not self.marks or obscured:
            self.board = []
            if self.engine or (self.armed_once and self.clips.policy == 'continuous' and self.store.run):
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
            self.engine = Practice(self.store, *self.marks, selected_only=self.selected_only)
        self.last = at
        self.board = self.engine.step(at, self.detector.detect(image))
        self._video(at, jpeg)

    def _video(self, at, jpeg):
        try:
            run = self.engine.run if self.engine else None
            if self.clips.policy == 'continuous' and self.store.run:
                run = self.store.run.id
            self.clips.frame(at, jpeg, run)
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
        self.board = []
        self.engine = self.detector = self.last = None
        self.clips.lead.clear()
        try:
            self.clips.close()
        except Exception:
            self._video_failure()
