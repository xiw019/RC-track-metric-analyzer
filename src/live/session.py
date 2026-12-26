"""One live camera session: connection, latest picture, track marks and automatic timing."""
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
from .practice import now_rows
from .devices import CameraDevice
from .receiver import HEIGHT, WIDTH, Receiver, WindowsReceiver, frame_rate, free_port, lan_addresses
from .track import TrackMap, scan_track

MINIMUM_SECONDS = 2
SCANS = 2    # Pictures searched for ordinary seams before the slow search for dotted mats.
TIMING_STOPPED = 'Timing stopped. Check storage and restart automatic timing.'
CAPTURE_CHANGED = 'The camera changed. Check the current view and try again.'
TIMING_ONLY = 'Only automatic timing uses track marks.'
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
    def __init__(self, folder: Path, activity_id: str, prior: dict, *, host: str = '0.0.0.0',
                 device: CameraDevice | None = None, practice: Continuous | None = None,
                 preview: bool = False, finish_scope: str | None = None):
        if preview and (not device or practice):
            raise ValueError('Manual preview requires a local camera.')
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.activity_id = activity_id
        # A manual capture only records. Automatic timing writes into the one Run its store reserved.
        self.practice = practice
        self.timing_failure = None
        self.finish_scope = finish_scope
        self._prior = prior if finish_scope and prior.get('scope') == finish_scope else {}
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
        self.area, self.finish = [], []
        self.finish_default = False  # the system chose self.finish
        self.parts: list[tuple[Path, list[float]]] = []
        self.refused = 0
        self.error = ''
        self._change = threading.Condition()
        self._picture: tuple[int, bytes] | None = None  # latest frame number and JPEG
        self._times: list[float] = []
        self._serial = 0  # one number per connection
        self._receiver: Receiver | None = None
        self._stopping = False
        self._map: TrackMap | None = None
        self._scan = None
        self._scan_cancel = threading.Event()
        self._track_state = None
        self._thread = threading.Thread(target=self._receive, daemon=True)
        self._thread.start()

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
                    # DirectShow is free. Start a new recording clock.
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
        self._picture = None
        self._clock.clear()
        if self.practice:
            self._invalidate_map()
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
        self._retrying_camera = True
        self.error = 'Camera disconnected. Retrying…'
        return 3

    def _arrived(self, index: int, seconds: float, image):
        if self.practice:
            if index == 0:
                self._offset = self._elapsed + (.1 if self._serial else 0) - seconds
            seconds += self._offset
        ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError('Cannot encode a live frame.')
        jpeg = data.tobytes()
        if self.practice:
            track = self._map
            lost = track and track.check.lost(seconds, image, guided=True)
            if lost:
                with self._change:
                    self._invalidate_map()
            try:
                if lost:
                    self.practice.disconnect('track_lost')
                self.practice.frame(seconds, image, jpeg, obscured=bool(track and track.check.misses))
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
            if self.practice:
                if self.practice.marks and self.practice.default and not self.finish:
                    self.finish, self.finish_default = self.practice.marks[1], True
                    self._remember()
                self._boxes = tuple((c['id'], c['position']['observed'], *map(round, c['position']['bbox']))
                                    for c in self.practice.board if c['position'])
                self._elapsed = seconds
                self._clock.append(time.monotonic())
            self._picture = index, jpeg
            if self.practice or self._preview_id:
                # Only a manual recording needs every capture time, to restore real time on save.
                del self._times[:-120]
            self._change.notify_all()

    # Requests -------------------------------------------------------------

    def _invalidate_map(self):
        if self._track_state not in ('ready', 'scanning'):
            return
        self._scan_cancel.set()
        self._track_state = 'lost'
        self._map = None
        self.area, self.finish = [], []
        self.practice.marks = None

    def require_capture(self, capture_id):
        """A preview Close must expire as soon as recording is requested."""
        with self._change:
            if self._switching or capture_id != (self._preview_id or self.recording_id):
                raise ValueError(CAPTURE_CHANGED)

    def _require_preview(self, preview_id):
        """Check the displayed view under the same lock as the requested change."""
        if (not self._preview_id or preview_id != self._preview_id or self._switching
                or self._stopping or not self._picture or not self._receiver):
            raise ValueError('Wait for a live camera picture.')

    def detect_track(self, *, reuse_finish=True):
        with self._change:
            if not self.practice:
                raise ValueError(TIMING_ONLY)
            if (not self._picture or self._stopping or self.practice.marks
                    or (self._scan and self._scan.is_alive())):
                raise ValueError('Wait for a live camera picture.')
            self._map = None
            self._track_state = 'scanning'
            self._scan_cancel = threading.Event()
            self._scan = threading.Thread(target=self._detect, daemon=True,
                                          args=(self._picture[1], self._scan_cancel, reuse_finish))
            self._scan.start()

    def _views(self, jpeg, cancel):
        """The requested picture, then the latest one each time the search needs another."""
        yield _decode(jpeg)
        for _ in range(SCANS - 1):
            with self._change:
                latest = self._picture and self._picture[1]
            if cancel.is_set() or not latest or latest is jpeg:
                return
            jpeg = latest
            yield _decode(jpeg)

    def _detect(self, jpeg, cancel, reuse_finish):
        track = None
        try:
            track = scan_track(self._views(jpeg, cancel), cancel)
            if track and not cancel.is_set():
                try:
                    track.extract_features()
                except (cv2.error, ValueError):
                    log.exception('Cannot prepare camera landmarks')
            with self._change:
                if cancel.is_set() or not self._picture:
                    return
                latest = self._picture[1]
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
            if reuse_finish and track and self._prior.get('finish'):
                try:
                    if track.check.same_view(self._prior.get('anchors')):
                        self.finish_default = self._prior.get('default', False)
                        self._apply_finish(self._prior['finish'], remember=False)
                except (ValueError, TypeError, IndexError, OverflowError):
                    self.finish = []

    def _apply_finish(self, line, *, remember):
        """A saved line can be shown before the driver draws a missing area."""
        # A default can end outside the picture. The cars that chose it crossed it inside.
        inside = self.finish_default or all(0 <= x <= WIDTH and 0 <= y <= HEIGHT for x, y in line)
        if (len(line) != 2 or not inside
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
            if (not self.practice or self._stopping or not track or track.id != key or track.check.misses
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
            self.finish_default = False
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

    def arm(self, *, remember=True):
        with self._change:
            if not self.practice or not self._picture or self._stopping or self._track_state == 'scanning':
                raise ValueError('Wait for a live camera picture.')
            projection = self._map.geometry(self.area, self.finish) if self._map else None
            if self._map:
                self.practice.store.save_map(self._map)
            if not projection:
                projection = dict(id=secrets.token_hex(12), width=WIDTH, height=HEIGHT,
                                  area=self.area, finish=self.finish)
            default = bool(self.finish) and self.finish_default
            self.practice.arm(self.area, self.finish, dict(projection, default=default), default=default)
            if remember and self.finish and not default:
                return self._remember()

    def _remember(self):
        """Keep the line for this view after a reconnection. Only a driver's line is saved for later Runs."""
        if self._map and not self._map.check.misses:
            self._prior = dict(scope=self.finish_scope, finish=self.finish, anchors=self._map.check.anchors(),
                               **(dict(default=True) if self.finish_default else {}))
            return self._prior

    def choose(self, token):
        with self._change:
            engine = self.practice.engine if self.practice else None
            if not engine or not engine.choices or self._stopping:
                raise ValueError('Car no longer available. Click a visible car.')
            engine.choices.choose(token)

    def set_marks(self, area, finish, *, track_id=None, begin=False):
        with self._change:
            if not self.practice:
                raise ValueError(TIMING_ONLY)
            # A detected map must be named. Marks drawn without one name none.
            if (track_id or None) != (self._map.id if self._map else None):
                raise ValueError('Track lost or changed. Detect the track again.')
            if self._track_state == 'scanning':
                raise ValueError('Wait for track detection to finish.')
            if self._track_state in ('missing', 'lost'):
                self._track_state = None
            if self.practice.marks:
                if [*map(tuple, area)] != [*map(tuple, self.area)]:
                    raise ValueError('End automatic timing before changing the track.')
                self.practice.draw(finish)
                self.finish, self.finish_default = finish, False
                return self._remember()
            self.finish_default &= [*map(tuple, finish)] == [*map(tuple, self.finish)]
            self.area, self.finish = area, finish
            if begin:
                return self.arm()

    def preview(self, serial: int, after: int, timeout: float = 1.):
        """Publish boxes with their own JPEG, independent of the status poll."""
        with self._change:
            def fresh():
                return self._stopping or (self._picture and (self._serial, self._picture[0]) > (serial, after))
            if not self._change.wait_for(fresh, timeout) or not self._picture:
                return None
            index, data = self._picture
            return self._serial, index, data, self._boxes, self._preview_id

    def status(self) -> dict:
        free_bytes = self.practice.store.free_bytes() if self.practice else None
        with self._change:
            failed = self.timing_failed
            live = bool(self._picture) and not self._switching and not failed
            now = self._times[-1] if live else None
            result = dict(
                state='live' if live else 'waiting', activity_id=self.activity_id,
                capture_id=self._preview_id or self.recording_id,
                device=self.device.name if self.device else None,
                addresses=[] if self.device else lan_addresses(), port=self.port, key=self.key, refused=self.refused,
                can_save=bool(self.parts) or (live and now - self._times[0] >= MINIMUM_SECONDS),
                width=WIDTH, height=HEIGHT, fps=frame_rate(self._times) if live else None,
                seconds=now - self._first if live else 0,
                area=self.area, finish=self.finish, cars=[], tracking=False,
                error=self.error, recordings=len(self.parts))
            if self._preview_id:
                result.update(preview_id=self._preview_id, can_save=False)
            if self._retrying_camera and not failed:
                result['retrying_camera'] = True
            if self.practice:
                self._timing_status(result, live, failed, free_bytes)
            return result

    def _timing_status(self, result, live, failed, free_bytes):
        p = self.practice
        if p.selected_only:
            hidden = self._map and self._map.check.misses
            result.update(selected_only=True, choices=p.engine.choices.visible if p.engine and not hidden else [])
        board, identifying = p.timing
        result.update(automatic=True, storage=p.clips.policy, cars=[dict(c) for c in board],
                      tracking=bool(p.marks) and not failed, can_save=True,
                      finish_default=bool(p.marks and p.default),
                      error=TIMING_STOPPED if failed else self.error or p.warning, recordings=p.clips.saved,
                      timing_health=dict(saved_at=p.store.saved_at, free_bytes=free_bytes,
                                         exits=[dict(item) for item in p.exits]),
                      has_saved_finish=bool(self._prior.get('finish')),
                      run_id=p.store.run.id, run_name=p.store.run.name, scope=p.store.scope,
                      engine='CPU', seconds=self._elapsed)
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
        if self._track_state:
            result['track'] = self._map.describe(result) if self._map else dict(state=self._track_state)
        result['now'] = now_rows(result['cars'], self.practice.store.projection)
        for car in result['cars']:
            car.pop('trail', None)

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
        self._thread.join(None if self.practice else 10)
        if self._scan:
            self._scan.join(3)
        if self.practice:
            try:
                self.practice.store.end_run('interrupted' if self.practice.failed else 'stopped')
            except Exception as exc:
                self._fail_timing(exc)
                log.exception('Could not close the live Run')
                raise
        return self.parts
