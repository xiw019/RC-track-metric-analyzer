"""One live camera session: connection, picture buffer, tracking and laps."""
from __future__ import annotations

from collections import deque
import logging
from pathlib import Path
import secrets
import threading

import cv2
import numpy as np

from .devices import CameraDevice
from .receiver import HEIGHT, WIDTH, Receiver, WindowsReceiver, frame_rate, free_port, lan_addresses
from .timing import LiveTracker, moving_boxes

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
                 device: CameraDevice | None = None):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.activity_id = activity_id
        self.host = host
        self.device = device
        self.port = 0 if device else free_port()
        # Short enough to type on a phone. The port is open only during a live session.
        self.key = '' if device else ''.join(secrets.choice('abcdefghjkmnpqrstuvwxyz23456789') for _ in range(10))
        self.area = setup.get('area') or []
        self.finish = setup.get('finish') or []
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
        self._threads = [threading.Thread(target=target, daemon=True) for target in (self._receive, self._track)]
        for thread in self._threads:
            thread.start()

    # Connection -----------------------------------------------------------

    def _receive(self):
        preferred = True
        while not self._stopping:
            part = self.folder / f'part-{secrets.token_hex(6)}.mp4'
            try:
                if self.device:
                    receiver = WindowsReceiver(self.device, part, self._arrived, preferred=preferred)
                else:
                    receiver = Receiver(self.port, self.key, part, self._arrived, host=self.host)
            except OSError:
                self.error = 'The video receiver could not start.'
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
            with self._change:
                self._receiver = None
                times, self._times = self._times, []
                if len(times) > 1 and times[-1] - times[0] >= MINIMUM_SECONDS:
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
            if self.device:
                if self._stopping:
                    return
                if preferred and not times:
                    # Older cameras may only support their default mode.
                    preferred = False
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
        ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError('Cannot encode a live frame.')
        with self._change:
            if index == 0:
                self._serial += 1
            self._times.append(seconds)
            self._frames.append((index, data.tobytes()))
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

    def set_marks(self, area, finish):
        with self._change:
            self.area, self.finish = area, finish
            self._tracker = None
            self._cars = []

    def _still(self, serial: int, index: int):
        """One chosen picture with a spread of others that show the empty track."""
        with self._change:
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
            if serial != self._serial or not self._frames:
                raise ValueError('The camera disconnected. Select the cars again.')
            previous = {car['name']: car['laps'] for car in self._cars}
            self._tracker, self._next, self.error = tracker, index + 1, ''
            # Keep earlier laps when a car is selected again after a lost connection.
            self._cars = [dict(id=car['id'], name=car['name'], laps=previous.get(car['name'], []),
                               position=None, lap_start=None) for car in cars]
            self._change.notify_all()

    def picture(self, serial: int, after: int, timeout: float = 1.) -> tuple[int, int, bytes] | None:
        """The newest frame that the caller has not shown yet."""
        with self._change:
            def fresh():
                return self._stopping or (self._frames and (self._serial, self._frames[-1][0]) > (serial, after))
            if not self._change.wait_for(fresh, timeout) or not self._frames:
                return None
            index, data = self._frames[-1]
            return self._serial, index, data

    def status(self) -> dict:
        with self._change:
            live = bool(self._frames)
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
            return dict(
                state='live' if live else 'waiting', activity_id=self.activity_id,
                device=self.device.name if self.device else None,
                addresses=[] if self.device else lan_addresses(), port=self.port, key=self.key, refused=self.refused,
                can_save=bool(self.parts) or (live and now - self._times[0] >= MINIMUM_SECONDS),
                width=WIDTH, height=HEIGHT, fps=rate, seconds=now - self._times[0] if live else 0,
                area=self.area, finish=self.finish, cars=cars, tracking=self._tracker is not None,
                engine=self._tracker.engine if self._tracker else None,
                behind=behind / rate if rate else 0, error=self.error, recordings=len(self.parts))

    def stop(self) -> list[tuple[Path, list[float]]]:
        with self._change:
            self._stopping = True
            receiver = self._receiver
            self._change.notify_all()
        if receiver:
            receiver.stop()
        for thread in self._threads:
            thread.join(10)
        return self.parts
