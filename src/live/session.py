"""One live camera session: connection, picture buffer, tracking and laps."""
from __future__ import annotations

from collections import deque
import errno
import logging
import math
from pathlib import Path
import secrets
import sqlite3
import threading
import time

import cv2
import numpy as np

from .continuous import Continuous
from .devices import CameraDevice
from .receiver import HEIGHT, WIDTH, Receiver, WindowsReceiver, frame_rate, free_port, lan_addresses
from .timing import LiveTracker, moving_boxes
from .track import TrackMap, scan_track

BUFFER_SECONDS = 30
MINIMUM_SECONDS = 2
TIMING_STOPPED = 'Timing stopped. Check storage and restart automatic timing.'
CAPTURE_CHANGED = 'The camera changed. Check the current view and try again.'
log = logging.getLogger(__name__)


def _decode(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def storage_full(error):
    """Follow explicit storage wrappers only, never text or incidental cleanup context."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError) and error.errno == errno.ENOSPC:
            return True
        if isinstance(error, sqlite3.Error) and getattr(error, 'sqlite_errorcode', None) == sqlite3.SQLITE_FULL:
            return True
        error = error.__cause__
    return False


class LiveSession:
    @staticmethod
    def marks_name(device: CameraDevice | None) -> str:
        return f'live-{device.id}.json' if device else 'live.json'

    def __init__(self, folder: Path, activity_id: str, setup: dict, *, host: str = '0.0.0.0',
                 device: CameraDevice | None = None, practice: Continuous | None = None,
                 preview: bool = False, finish_scope: str | None = None):
        if preview and (not device or practice):
            raise ValueError('Manual preview requires a local camera.')
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.activity_id = activity_id
        self.practice = practice
        self.timing_failure = None
        self.run = practice.store.run if practice and practice.store.scope in ('all', 'selected') else None
        self.finish_scope = finish_scope
        self._prior = {}
        if self.run and device:
            if finish_scope and setup.get('scope') == finish_scope:
                self._prior = setup
            elif 'scope' not in setup and setup.get('session') == activity_id:
                self._prior = setup
        self._clock = deque(maxlen=60)
        self._boxes = ()
        self._elapsed = self._offset = 0.
        self.recording_id = secrets.token_hex(12)
        self._preview_id = secrets.token_hex(12) if preview else None
        self._switching = False
        self._retrying_camera = False
        self._first = None
        self._cancel = threading.Event()
        self.host = host
        self.device = device
        self.port = 0 if device else free_port()
        # Short enough to type on a phone. The port is open only during a live session.
        self.key = '' if device else ''.join(secrets.choice('abcdefghjkmnpqrstuvwxyz23456789') for _ in range(10))
        self.area = setup.get('area') or []
        self.finish = setup.get('finish') or []
        if self.run:
            self.area, self.finish = [], []
        self.parts: list[tuple[Path, list[float]]] = []
        self.refused = 0
        self.error = ''
        self._change = threading.Condition()
        self._frames: deque[tuple[int, bytes]] = deque()
        self._times: list[float] = []
        self._serial = 0  # one number per connection
        self._tracker: LiveTracker | None = None
        self._next = 0
        self._cars: list[dict] = []
        self._roster: dict[int, dict] = {}
        self._receiver: Receiver | None = None
        self._stopping = False
        self._map: TrackMap | None = None
        self._scan = None
        self._scan_cancel = threading.Event()
        self._track_state = None
        tasks = (self._receive,) if practice else (self._receive, self._track)
        self._threads = [threading.Thread(target=target, daemon=True) for target in tasks]
        for thread in self._threads:
            thread.start()

    # Connection -----------------------------------------------------------

    @property
    def timing_failed(self):
        return bool(self.practice and self.practice.failed)

    def _fail_timing(self, error):
        with self._change:
            self.practice.failed = True
            # Retain only a reason code. A later cleanup failure must not overwrite it.
            if storage_full(error):
                self.timing_failure = 'storage_full'

    def _receive(self):
        preferred = True
        while not self._stopping:
            part = self.folder / f'part-{secrets.token_hex(6)}.mp4'
            target = None if self.practice or self._preview_id else part
            try:
                if self.device:
                    receiver = WindowsReceiver(self.device, target, self._arrived, preferred=preferred)
                else:
                    receiver = Receiver(self.port, self.key, target, self._arrived, host=self.host)
            except OSError:
                with self._change:
                    self._retrying_camera = False
                    self.error = 'The video receiver could not start.'
                return
            self._run_receiver(receiver)
            with self._change:
                had_frames = bool(self._times)
                self._finish_connection(part)
                if self._switching:
                    # DirectShow is free. Keep the marks and start a new recording clock.
                    self._preview_id = None
                    self._switching = False
                    continue
                if self.timing_failed:
                    self._retrying_camera = False
                    self.error = TIMING_STOPPED
                    return
                if self._stopping:
                    return
                if self.device and preferred and not had_frames:
                    # Try the camera's default mode before reporting a disconnection.
                    preferred = False
                    continue
                delay = self._retry_delay(receiver, had_frames)
            if delay is None or (delay and self._cancel.wait(delay)):
                return

    def _run_receiver(self, receiver):
        with self._change:
            self._receiver = receiver
            stopping = self._stopping
        if stopping:
            receiver.stop()
        try:
            receiver.run()
        except Exception:
            log.exception('Live video capture stopped')
            self.error = 'Video capture stopped unexpectedly.'
        if self.practice:
            try:
                self.practice.disconnect('stopped' if self._stopping else 'disconnected')
            except Exception as exc:
                self._fail_timing(exc)
                log.exception('Could not close practice records')

    def _finish_connection(self, part):
        """Clear the old view and detach its timestamps under the frame lock."""
        self._receiver = None
        times, self._times = self._times, []
        if self.practice or self._preview_id:
            self._first = None
        elif len(times) > 1 and times[-1] - times[0] >= MINIMUM_SECONDS:
            self.parts.append((part, times))
        else:
            part.unlink(missing_ok=True)
        self._frames.clear()
        self._clock.clear()
        if not self._switching:
            self._invalidate_map()
            if self.run:
                self.practice.marks = None
                self.area, self.finish = [], []
                self._track_state = 'lost' if self._serial else None
        self._change.notify_all()

    def _retry_delay(self, receiver, had_frames):
        """Return seconds until the next connection, or None to stop receiving."""
        if not self.device:
            if receiver.rejected:
                self.refused += 1
                return 0
            return 0 if receiver.connected else 1
        if not self.practice and not self._preview_id:
            self.error = ('Camera disconnected. Save the recording or close the camera.' if had_frames else
                          'Cannot open this camera. Close other camera apps and check Windows privacy settings.')
            return None
        if self._preview_id and had_frames:
            self._preview_id = secrets.token_hex(12)
            self.area, self.finish = [], []
        self._retrying_camera = True
        self.error = 'Camera disconnected. Retrying…'
        return 3

    def _arrived(self, index: int, seconds: float, image):
        if self.run:
            if index == 0:
                self._offset = self._elapsed + (.1 if self._serial else 0) - seconds
            seconds += self._offset
        ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError('Cannot encode a live frame.')
        jpeg = data.tobytes()
        track = self._map
        lost = track and track.check.lost(seconds, image, guided=bool(self.run))
        if lost:
            with self._change:
                self._invalidate_map()
        if self.practice:
            try:
                if lost:
                    self.practice.disconnect('track_lost')
                obscured = bool(self.run and track and track.check.misses)
                self.practice.frame(seconds, image, jpeg, obscured=obscured)
            except Exception as exc:
                self._fail_timing(exc)
                raise
        with self._change:
            if index == 0:
                self._first = seconds
                self._retrying_camera = False
                self.error = ''
                self._serial += 1
            self._times.append(seconds)
            if self.run:
                self._boxes = tuple((c['id'], c['position']['observed'], *map(round, c['position']['bbox']))
                                    for c in self.practice.board if c['position'])
                self._elapsed = seconds
            if self.practice:
                self._clock.append(time.monotonic())
            self._frames.append((index, jpeg))
            if self.practice or self._preview_id:
                del self._times[:-120]
                while len(self._frames) > 1:
                    self._frames.popleft()
                self._change.notify_all()
                return
            while seconds - self._times[self._frames[0][0]] > BUFFER_SECONDS:
                self._frames.popleft()
            self._change.notify_all()

    # Tracking -------------------------------------------------------------

    def _frame(self, index: int) -> bytes | None:
        if not self._frames:
            return None
        offset = index - self._frames[0][0]
        return self._frames[offset][1] if 0 <= offset < len(self._frames) else None

    def _track(self):
        while True:
            with self._change:
                self._change.wait_for(lambda: self._stopping or (self._tracker and self._frames
                                                                 and self._frames[-1][0] >= self._next))
                if self._stopping:
                    return
                tracker, index = self._tracker, self._next
                data = self._frame(index)
                if data is None:
                    self._tracker = None
                    self.error = 'This computer could not keep up. Select the cars again.'
                    continue
                times = self._times
            try:
                tracker.update(index, _decode(data))
                # Crossings do not need checking on every frame.
                laps = tracker.new_laps(times[:index + 1]) if index % 6 == 0 else None
            except Exception:
                log.exception('Live tracking failed')
                with self._change:
                    if self._tracker is tracker:
                        self._tracker = None
                        self.error = 'Live tracking stopped. Select the cars again.'
                continue
            with self._change:
                if self._tracker is not tracker:
                    continue
                self._next = index + 1
                for i, car in enumerate(self._cars):
                    car['position'] = tracker.position(i)
                    for lap in laps[i] if laps else ():
                        car['laps'].append(dict(number=len(car['laps']) + 1, time=lap['time'],
                                                estimated=lap['estimated']))
                    car['lap_start'] = tracker.lap_start(i)

    # Requests -------------------------------------------------------------

    def _invalidate_map(self):
        # A new view or connection invalidates tracking even without a detected map.
        self._tracker = None
        for car in self._cars:
            car['position'] = car['lap_start'] = None
        if self._track_state not in ('ready', 'scanning'):
            return
        self._scan_cancel.set()
        self._track_state = 'lost'
        self._map = None
        self.area, self.finish = [], []
        if self.practice:
            self.practice.marks = None

    def require_capture(self, capture_id):
        """A preview Close must expire as soon as recording is requested."""
        with self._change:
            if self._switching or capture_id != (self._preview_id or self.recording_id):
                raise ValueError(CAPTURE_CHANGED)
            return self._preview_id

    def _require_preview(self, preview_id):
        """Check the displayed view under the same lock as the requested change."""
        if (not self._preview_id or preview_id != self._preview_id or self._switching
                or self._stopping or not self._frames or not self._receiver):
            raise ValueError('Wait for a live camera picture.')

    def detect_track(self, *, reuse_finish=True, capture_id=None):
        with self._change:
            if self._preview_id:
                self._require_preview(capture_id)
            if (not self._frames or self._stopping or self._switching or self._tracker
                    or (self.practice and self.practice.marks)
                    or (self._scan and self._scan.is_alive())):
                raise ValueError('Wait for a live camera picture.')
            self._map = None
            self._track_state = 'scanning'
            self._scan_cancel = threading.Event()
            self._scan = threading.Thread(target=self._detect, daemon=True,
                                          args=(self._frames[-1][1], self._scan_cancel, reuse_finish))
            self._scan.start()

    def _detect(self, jpeg, cancel, reuse_finish):
        track = None
        try:
            track = scan_track(_decode(jpeg), cancel)
            if track and self.run and not cancel.is_set():
                try:
                    track.extract_features()
                except (cv2.error, ValueError):
                    log.exception('Cannot prepare camera landmarks')
            with self._change:
                if cancel.is_set() or not self._frames:
                    return
                latest = self._frames[-1][1]
            if track and not track.check.matches(_decode(latest)):
                track = None
        except Exception:
            log.exception('Live track detection failed')
            track = None
        with self._change:
            if cancel.is_set():
                return
            self._map = track
            self._track_state = 'ready' if track else 'missing'
            # A new view cannot inherit the finish line of another layout.
            self.area, self.finish = (track.area if track else []), []
            if reuse_finish and track and self.run and self._prior.get('finish'):
                try:
                    if track.check.same_view(self._prior.get('anchors')):
                        self._apply_finish(self._prior['finish'], remember=False)
                except (ValueError, TypeError, IndexError, OverflowError):
                    self.finish = []

    def _apply_finish(self, line, *, remember):
        """A saved line can be shown before the driver draws a missing area."""
        if (len(line) != 2 or not all(0 <= x <= WIDTH and 0 <= y <= HEIGHT for x, y in line)
                or math.dist(*line) < 2):
            return
        self.finish = line
        if self.area:
            try:
                return self.arm(remember=remember)
            except ValueError:
                self.finish = []

    def floor(self, key, *, active=False):
        with self._change:
            track = self._map
            if (not self.run or self._stopping or not track or track.id != key or track.check.misses
                    or not active and (self.practice.marks or track.reviewed)):
                raise ValueError('The camera or map changed. Check the match again.')
            return track, track.observation(self.area, self.finish)

    def review(self, key, original, save, accepted, finish):
        """Recheck the exact view after matching outside the frame lock."""
        with self._change:
            track, current = self.floor(key)
            if current['outer'] != original['outer'] or current['finish'] != original['finish']:
                raise ValueError('The camera or map changed. Check the match again.')
            decision = save()
            track.reviewed = True
            if not accepted:
                return
            track.registration = decision
            return self._apply_finish(finish, remember=True)

    def track_image(self, key):
        with self._change:
            return self._map.jpeg if self._map and self._map.id == key else None

    def record(self, preview_id: str):
        """Only the current manual preview can transition to recording."""
        with self._change:
            self._require_preview(preview_id)
            if self._track_state == 'scanning':
                raise ValueError('Wait for a live camera picture.')
            self._switching = True
            receiver = self._receiver
        receiver.stop()

    def arm(self, *, selected_only=False, remember=True):
        with self._change:
            if not self.practice or not self._frames or self._stopping or self._track_state == 'scanning':
                raise ValueError('Wait for a live camera picture.')
            projection = self._map.geometry(self.area, self.finish) if self.run and self._map else None
            if self.run and not projection:
                projection = dict(id=secrets.token_hex(12), width=WIDTH, height=HEIGHT,
                                  area=self.area, finish=self.finish)
            self.practice.arm(self.area, self.finish, selected_only=selected_only or bool(self._map),
                              projection=projection)
            if remember and self.run and self.device and self._map and not self._map.check.misses:
                self._prior = dict(scope=self.finish_scope, finish=self.finish,
                                   anchors=self._map.check.anchors())
                return self._prior

    def choose(self, token):
        with self._change:
            engine = self.practice.engine if self.practice else None
            if not engine or not engine.choices or self._stopping:
                raise ValueError('Car no longer available. Click a visible car.')
            engine.choices.choose(token)

    def set_marks(self, area, finish, *, track_id=None, begin=False, capture_id=None):
        with self._change:
            if self._preview_id:
                self._require_preview(capture_id)
            if self.run and self._map and track_id != self._map.id:
                raise ValueError('Track lost or changed. Detect the track again.')
            if track_id and (not self._map or self._map.id != track_id):
                raise ValueError('Track lost or changed. Detect the track again.')
            if self._track_state == 'scanning':
                raise ValueError('Wait for track detection to finish.')
            if self._track_state in ('missing', 'lost'):
                self._track_state = None
            if self.practice and self.practice.marks:
                raise ValueError('End automatic timing before changing the track.')
            self.area, self.finish = area, finish
            self._tracker = None
            self._cars = []
            self._roster.clear()
            if self.run and begin:
                return self.arm()

    def _still(self, serial: int, index: int):
        """One chosen picture with a spread of others that show the empty track."""
        with self._change:
            if self._track_state == 'scanning':
                raise ValueError('Wait for track detection to finish.')
            if self._preview_id:
                raise ValueError('Start recording before selecting cars.')
            chosen = self._frame(index) if serial == self._serial else None
            if chosen is None:
                raise ValueError('That picture is too old. Select the cars on a new one.')
            picks = np.linspace(0, len(self._frames) - 1, min(15, len(self._frames)), dtype=int)
            pictures = [self._frames[i][1] for i in picks]
        return _decode(chosen), [_decode(data) for data in pictures]

    def find_cars(self, serial: int, index: int) -> list[list[float]]:
        return moving_boxes(*self._still(serial, index), self.area)

    def select_cars(self, serial: int, index: int, cars: list[dict]):
        with self._change:
            if len(self.finish) != 2:
                raise ValueError('Draw the finish line first.')
            fps = frame_rate(self._times)
            finish, area = self.finish, self.area
        tracker = LiveTracker(index, *self._still(serial, index), cars, fps, finish, area)
        with self._change:
            if (serial != self._serial or not self._frames or self._track_state == 'scanning'
                    or self.finish != finish or self.area != area):
                raise ValueError('The camera disconnected. Select the cars again.')
            self._roster.update((c['id'], c) for c in self._cars)
            self._tracker, self._next, self.error = tracker, index + 1, ''
            # Keep earlier laps when a car is selected again after a lost connection.
            self._cars = [dict(id=car['id'], name=car['name'], laps=list(self._roster.get(car['id'], {}).get('laps', ())),
                               position=None, lap_start=None) for car in cars]
            self._roster.update((c['id'], c) for c in self._cars)
            self._change.notify_all()

    def picture(self, serial: int, after: int, timeout: float = 1.) -> tuple[int, int, bytes] | None:
        result = self.preview(serial, after, timeout)
        return result[:3] if result else None

    def preview(self, serial: int, after: int, timeout: float = 1.):
        """Publish boxes with their own JPEG, independent of the status poll."""
        with self._change:
            def fresh():
                return self._stopping or (self._frames and (self._serial, self._frames[-1][0]) > (serial, after))
            if not self._change.wait_for(fresh, timeout) or not self._frames:
                return None
            index, data = self._frames[-1]
            return self._serial, index, data, self._boxes, self._preview_id

    def status(self) -> dict:
        free_bytes = self.practice.store.free_bytes() if self.practice else None
        with self._change:
            failed = self.timing_failed
            live = bool(self._frames) and not self._switching and not failed
            now = self._times[-1] if live else None
            cars = []
            for car in self._cars:
                times = [lap['time'] for lap in car['laps']]
                start = car['lap_start']
                cars.append(dict(id=car['id'], name=car['name'], laps=[dict(lap) for lap in car['laps']],
                                 best=min(times, default=None), position=car['position'],
                                 current=now - start if live and start is not None else None))
            behind = self._frames[-1][0] + 1 - self._next if live and self._tracker else 0
            rate = frame_rate(self._times) if live else None
            result = dict(
                state='live' if live else 'waiting', activity_id=self.activity_id,
                capture_id=self._preview_id or self.recording_id,
                device=self.device.name if self.device else None,
                addresses=[] if self.device else lan_addresses(), port=self.port, key=self.key, refused=self.refused,
                can_save=bool(self.parts) or (live and now - self._times[0] >= MINIMUM_SECONDS),
                width=WIDTH, height=HEIGHT, fps=rate, seconds=now - self._first if live else 0,
                area=self.area, finish=self.finish, cars=cars, tracking=self._tracker is not None,
                engine=self._tracker.engine if self._tracker else None,
                behind=behind / rate if rate else 0, error=self.error, recordings=len(self.parts))

            if self._roster:
                result['roster'] = [dict(id=c['id'], name=c['name'], count=len(c['laps']))
                                    for c in self._roster.values()]
            if self._preview_id:
                result.update(preview_id=self._preview_id, can_save=False)
            if self._retrying_camera and not failed:
                result['retrying_camera'] = True
            if self.practice:
                p = self.practice
                engine = p.engine
                if p.selected_only:
                    hidden = self.run and self._map and self._map.check.misses
                    result.update(selected_only=True, choices=engine.choices.visible if engine and not hidden else [])
                board, identifying = p.timing
                result.update(automatic=True, storage=p.clips.policy, cars=[dict(c) for c in board],
                              tracking=bool(p.marks) and not failed, can_save=True,
                              error=TIMING_STOPPED if failed else self.error or p.warning, recordings=p.clips.saved)
                result['timing_health'] = dict(saved_at=p.store.saved_at, free_bytes=free_bytes,
                                               exits=[dict(item) for item in p.exits])
                if live and self._clock:
                    result['delay'] = time.monotonic() - self._clock[-1]
                    if (identifying and result['tracking'] and not p.selected_only and result['delay'] <= 1
                            and not self._retrying_camera and not self._stopping):
                        result['identifying'] = identifying
                    if len(self._clock) >= 5:
                        span = self._clock[-1] - self._clock[0]
                        result['processed_fps'] = round((len(self._clock)-1) / max(.001, span), 1)
                if failed:
                    result['timing_failed'] = True
                    if self.timing_failure:
                        result['timing_failure'] = self.timing_failure
                if getattr(p.store, 'photo_limit_reached', False):
                    result['photo_limit_reached'] = True
                if getattr(p.store, 'unlinked_clips', None):
                    result['unlinked_clips'] = p.store.unlinked_clips
            if self.run:
                result.update(has_saved_finish=bool(self._prior.get('finish')),
                              run_id=self.run.id, run_name=self.run.name, scope=p.store.scope,
                              engine='CPU', seconds=self._elapsed)
            if self._track_state:
                result['track'] = self._map.describe(result) if self._map else dict(state=self._track_state)
            for car in result['cars']:
                car.pop('trail', None)
            return result

    def stop(self) -> list[tuple[Path, list[float]]]:
        with self._change:
            self._stopping = True
            self._retrying_camera = False
            self._cancel.set()
            self._scan_cancel.set()
            receiver = self._receiver
            self._change.notify_all()
        if receiver:
            receiver.stop()
        for thread in self._threads:
            thread.join(None if self.practice else 10)
        if self._scan:
            self._scan.join(3)
        if self.run:
            try:
                self.practice.store.end_run('interrupted' if self.practice.failed else 'stopped')
            except Exception as exc:
                self._fail_timing(exc)
                log.exception('Could not close the live Run')
                raise
        return self.parts
