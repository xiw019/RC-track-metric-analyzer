"""One live camera session: connection, picture buffer, tracking and laps."""
from __future__ import annotations

from collections import deque
import logging
import math
from pathlib import Path
import secrets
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
log = logging.getLogger(__name__)


def _decode(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


class LiveSession:
    @staticmethod
    def marks_name(device: CameraDevice | None) -> str:
        return f'live-{device.id}.json' if device else 'live.json'

    def __init__(self, folder: Path, activity_id: str, setup: dict, *, host: str = '0.0.0.0',
                 device: CameraDevice | None = None, practice: Continuous | None = None,
                 preview: bool = False, finish_scope: str | None = None, guarded: bool = False):
        if preview and (not device or practice):
            raise ValueError('Manual preview requires a local camera.')
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.activity_id = activity_id
        self.capture_id = secrets.token_hex(12)
        self.guarded = guarded
        self.setup_warning = ''
        self.practice = practice
        self.run = practice.store.run if practice and practice.store.scope in ('all', 'selected') else None
        self.finish_scope = finish_scope
        self._prior = {}
        self._suggested_line = None
        if self.run and device:
            if finish_scope and setup.get('scope') == finish_scope:
                self._prior = setup
            elif 'scope' not in setup and setup.get('session') == activity_id:
                self._prior = setup
        self._clock = deque(maxlen=60)
        self._boxes = ()
        self._elapsed = self._offset = 0.
        self._preview_id = secrets.token_hex(12) if preview else None
        self._switching = False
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
        self._receiver: Receiver | None = None
        self._stopping = False
        self._map: TrackMap | None = None
        self._scan = None
        self._scan_cancel = threading.Event()
        self._track_state = None
        self._receiver_failed = False
        tasks = (self._receive,) if practice else (self._receive, self._track)
        self._threads = [threading.Thread(target=target, daemon=True) for target in tasks]
        for thread in self._threads:
            thread.start()

    # Connection -----------------------------------------------------------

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
                self.error = 'The video receiver could not start.'
                self._receiver_failed = True
                return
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
                except Exception:
                    log.exception('Could not close practice records')
                    self.practice.failed = True
            with self._change:
                self._receiver = None
                if not self._switching:
                    self._invalidate_map()
                    if self.run:
                        self.practice.marks = None
                        self.area, self.finish = [], []
                        self._track_state = 'lost' if self._serial else None
                        self._clock.clear()
                times, self._times = self._times, []
                if self.practice or self._preview_id:
                    self._first = None
                elif len(times) > 1 and times[-1] - times[0] >= MINIMUM_SECONDS:
                    self.parts.append((part, times))
                else:
                    part.unlink(missing_ok=True)
                self._frames.clear()
                # A new connection starts a new clock, so cars are selected again.
                self._tracker = None
                for car in self._cars:
                    car['position'] = None
                    car['lap_start'] = None
                self._change.notify_all()
                if self._switching:
                    # The old FFmpeg process has released DirectShow. Reopen the
                    # same input with an output file and a fresh recording clock.
                    self._preview_id = None
                    self._switching = False
                    continue
            if self.practice and self.practice.failed:
                self.error = 'Timing stopped. Check storage and restart automatic timing.'
                return
            if self.device:
                if self._stopping:
                    return
                if preferred and not times:
                    # Older cameras may only support their default mode.
                    preferred = False
                    continue
                if self.practice or self._preview_id:
                    self.error = 'Camera disconnected. Retrying…'
                    self._cancel.wait(3)
                    continue
                self.error = ('Camera disconnected. Save the recording or close the camera.' if times else
                              'Cannot open this camera. Close other camera apps and check Windows privacy settings.')
                return
            if receiver.rejected:
                self.refused += 1
            elif not receiver.connected and not self._stopping:
                # Do not spin when the port is unavailable.
                threading.Event().wait(1)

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
        if track and track.check.lost(seconds, image, guided=bool(self.run)):
            with self._change:
                self._invalidate_map()
            if self.practice:
                try:
                    self.practice.disconnect('track_lost')
                except Exception:
                    self.practice.failed = True
                    raise
        if self.practice:
            try:
                obscured = bool(self.run and track and track.check.misses)
                self.practice.frame(seconds, image, jpeg, obscured=obscured)
            except Exception:
                self.practice.failed = True
                raise
        with self._change:
            if index == 0:
                self._first = seconds
                self.error = ''
                self._serial += 1
            self._times.append(seconds)
            if self.run:
                self._boxes = tuple((c['id'], c['position']['observed'], *map(round, c['position']['bbox']))
                                    for c in self.practice.board if c['position'])
                self._elapsed = seconds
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
        if self._track_state not in ('ready', 'scanning'):
            return
        self._scan_cancel.set()
        self._track_state = 'lost'
        self._map = None
        self.area, self.finish = [], []
        self._tracker = None
        for car in self._cars:
            car['position'] = car['lap_start'] = None
        if self.practice:
            self.practice.marks = None

    def detect_track(self, *, reuse_finish=True):
        with self._change:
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
            self._suggested_line = None
            if reuse_finish and track and self.run and self._prior.get('finish'):
                try:
                    if track.check.same_view(self._prior.get('anchors'), self._prior['finish'],
                                             self._prior.get('nearby')):
                        self._apply_finish(self._prior['finish'], remember=False)
                except (ValueError, TypeError, IndexError, OverflowError, cv2.error):
                    self.finish = []

    def _apply_finish(self, line, *, remember):
        """A saved line can be shown before the driver draws a missing area."""
        if (len(line) != 2 or not all(0 <= x <= WIDTH and 0 <= y <= HEIGHT for x, y in line)
                or math.dist(*line) < 2):
            return
        self.finish = line
        self._suggested_line = [tuple(point) for point in line]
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
            if (self._track_state == 'scanning' or not self._preview_id
                    or self._preview_id != preview_id or self._switching
                    or not self._frames or not self._receiver or self._stopping):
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
            if remember and self.run and self._map and not self._map.check.misses:
                marks = dict(scope=self.finish_scope, finish=self.finish, anchors=self._map.check.anchors(),
                             nearby=self._map.check.finish_edges(self.finish))
                if self.device:
                    self._prior = marks
                # A projected line belongs to the original reference. Only a redraw replaces it.
                if self._suggested_line != [tuple(point) for point in self.finish]:
                    reference = self._map.observation(self.area, self.finish)
                    reference.update(source=self._map.id, session=self.activity_id)
                    return dict(marks, reference=reference)
                return marks

    def choose(self, token):
        with self._change:
            engine = self.practice.engine if self.practice else None
            if not engine or not engine.choices or self._stopping or (self._map and self._map.check.misses):
                raise ValueError('Car no longer available. Click a visible car.')
            engine.choices.choose(token)

    def finish_from_map(self, track_id, points):
        """Resolve the displayed map only. set_marks rechecks its ID before applying."""
        with self._change:
            track = self._map
            if not track or track.id != track_id or track.check.misses or self._stopping:
                raise ValueError('Track lost or changed. Detect the track again.')
            return track.finish_pixels(points)

    def set_marks(self, area, finish, *, track_id=None, begin=False):
        with self._change:
            if self.run and self._map and track_id != self._map.id:
                raise ValueError('Track lost or changed. Detect the track again.')
            if track_id and (not self._map or self._map.id != track_id or self._map.check.misses):
                raise ValueError('Track lost or changed. Detect the track again.')
            if self._track_state == 'scanning':
                raise ValueError('Wait for track detection to finish.')
            if self._track_state in ('missing', 'lost'):
                self._track_state = None
            if self.practice and self.practice.marks:
                raise ValueError('End automatic timing before changing the track.')
            previous = self.area, self.finish
            self.area, self.finish = area, finish
            if self.run and begin:
                try:
                    return self.arm()
                except ValueError:
                    self.area, self.finish = previous
                    raise
            self._tracker = None
            self._cars = []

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
            previous = {car['name']: car['laps'] for car in self._cars}
            self._tracker, self._next, self.error = tracker, index + 1, ''
            # Keep earlier laps when a car is selected again after a lost connection.
            self._cars = [dict(id=car['id'], name=car['name'], laps=previous.get(car['name'], []),
                               position=None, lap_start=None) for car in cars]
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
            return self._serial, index, data, self._boxes

    def _phase(self, live):
        """Describe the current action without changing the legacy tracking flag."""
        if self._stopping:
            return 'finalizing'
        if self.practice.failed or self._receiver_failed:
            return 'interrupted'
        if not live:
            return 'reconnecting' if self._serial or self.error else 'connecting'
        if self._track_state in ('lost', 'scanning', 'missing'):
            return self._track_state
        if self._map and self._map.check.misses:
            return 'obscured'
        if not self.practice.marks:
            if not self._map and not self.area and not self.finish:
                return 'preview'
            return 'area' if not self.area else 'finish'
        detector = self.practice.detector
        if not detector or detector.reference is None:
            return 'warming'
        return 'timing' if self.practice.board else 'waiting'

    def status(self) -> dict:
        with self._change:
            live = bool(self._frames) and not self._switching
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
                capture_id=self.capture_id, setup_warning=self.setup_warning,
                state='live' if live else 'waiting', activity_id=self.activity_id,
                device=self.device.name if self.device else None,
                addresses=[] if self.device else lan_addresses(), port=self.port, key=self.key, refused=self.refused,
                can_save=bool(self.parts) or (live and now - self._times[0] >= MINIMUM_SECONDS),
                width=WIDTH, height=HEIGHT, fps=rate, seconds=now - self._first if live else 0,
                area=self.area, finish=self.finish, cars=cars, tracking=self._tracker is not None,
                engine=self._tracker.engine if self._tracker else None,
                behind=behind / rate if rate else 0, error=self.error, recordings=len(self.parts))

            if self._preview_id:
                result.update(preview_id=self._preview_id, can_save=False)
            if self.practice:
                p = self.practice
                engine = p.engine
                if p.selected_only:
                    hidden = self.run and self._map and self._map.check.misses
                    result.update(selected_only=True, choices=engine.choices.visible if engine and not hidden else [])
                    if engine and not hidden:
                        result['selection'] = engine.choices.outcome
                result.update(automatic=True, storage=p.clips.policy, cars=[dict(c) for c in p.board],
                              tracking=bool(p.marks) and not p.failed, can_save=True,
                              error=self.error or p.warning, recordings=p.clips.saved)
            if self.run:
                result.update(phase=self._phase(live), has_timed=p.armed_once,
                              recording_video=p.clips.writer is not None,
                              has_saved_finish=bool(self._prior.get('finish')),
                              run_id=self.run.id, run_name=self.run.name, scope=p.store.scope,
                              engine='CPU', seconds=self._elapsed)
                if len(self._clock) >= 5:
                    span = self._clock[-1] - self._clock[0]
                    result['processed_fps'] = round((len(self._clock)-1) / max(.001, span), 1)
                    result['delay'] = time.monotonic() - self._clock[-1]
            if self._track_state:
                result['track'] = self._map.describe(result) if self._map else dict(state=self._track_state)
            for car in result['cars']:
                car.pop('trail', None)
            return result

    def stop(self) -> list[tuple[Path, list[float]]]:
        with self._change:
            self._stopping = True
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
            self.practice.store.end_run('interrupted' if self.practice.failed else 'stopped')
        return self.parts
