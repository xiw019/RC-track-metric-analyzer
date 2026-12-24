"""Receive one RTMP stream from a phone with the bundled FFmpeg.

FFmpeg stores the untouched stream and also hands over small decoded frames.
Each frame keeps the capture time written by the phone, so network delays and
dropped frames do not change a lap time.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import re
import socket
import subprocess
import threading
import time

import numpy as np

from ..core.encoding import encoder
from .devices import CameraDevice

WIDTH, HEIGHT = 1280, 720
PORTS = range(1935, 1945)
APP = 'live'
STALL_SECONDS = 8
_FRAME = re.compile(r'\] n: *(\d+) pts: *(-?\d+) ')
_BASE = re.compile(r'config in time_base: (\d+)/(\d+)')


def free_port() -> int:
    for port in PORTS:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(('0.0.0.0', port))
            except OSError:
                continue
            return port
    raise OSError('No free port for the phone camera.')


def lan_addresses() -> list[str]:
    """This computer's addresses on each local network. Sends no packets."""
    found = []
    for target in ('192.168.0.1', '10.0.0.1', '172.16.0.1', '172.20.10.1', '8.8.8.8'):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            try:
                probe.connect((target, 9))
                address = probe.getsockname()[0]
            except OSError:
                continue
        if address not in found and not address.startswith(('127.', '0.', '169.254.')):
            found.append(address)
    return found


class Receiver:
    """One connection. `on_frame(index, seconds, image)` runs on the reader thread."""

    def __init__(self, port: int, key: str, target: Path | None, on_frame, *, host: str = '0.0.0.0'):
        address = f'rtmp://{host}:{port}/{APP}/{key}'
        self._start(target, on_frame, [
            '-nostdin', '-analyzeduration', '1000000', '-probesize', '1000000',
            '-listen', '1', '-i', address], ['-c', 'copy'], local=False)

    def _start(self, target, on_frame, source, recording, *, local: bool):
        self.local = local
        self._closed = threading.Event()
        self._stop_lock = threading.Lock()
        self.target = target
        self.times: deque[float] = deque()
        self.rejected = False
        self.connected = False
        self._on_frame = on_frame
        self._ready = threading.Condition()
        self._base = 0.001
        self._finished = False
        self._last = time.monotonic()
        size = f'{WIDTH}:{HEIGHT}'
        output = [] if target is None else [
            '-map', '0:v:0', *recording, '-f', 'mp4',
            '-movflags', '+frag_keyframe+empty_moov+default_base_moof', str(target)]
        self.process = subprocess.Popen(
            [encoder(), '-y', '-hide_banner', '-nostats', '-loglevel', 'info', *source,
             *output,
             '-map', '0:v:0', '-vf',
             f'showinfo=checksum=0,scale={size}:force_original_aspect_ratio=decrease,'
             f'pad={size}:(ow-iw)/2:(oh-ih)/2',
             '-fps_mode', 'passthrough', '-pix_fmt', 'bgr24', '-f', 'rawvideo', 'pipe:1'],
            stdin=subprocess.PIPE if local else subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self._log = threading.Thread(target=self._read_log, daemon=True)
        self._log.start()
        threading.Thread(target=self._watch, daemon=True).start()

    def _read_log(self):
        for raw in self.process.stderr:
            line = raw.decode('utf-8', 'replace')
            # FFmpeg warns about a wrong key and then accepts the stream anyway.
            if 'Unexpected stream' in line or "App field don't match" in line:
                self.rejected = True
                self.process.kill()
            elif match := _FRAME.search(line):
                with self._ready:
                    self.times.append(int(match[2]) * self._base)
                    self._ready.notify_all()
            elif match := _BASE.search(line):
                self._base = int(match[1]) / int(match[2])
        self.process.stderr.close()
        with self._ready:
            self._finished = True
            self._ready.notify_all()

    def _watch(self):
        """Time a blocked input, excluding the work done by the frame callback."""
        while not self._closed.wait(.5) and self.process.poll() is None:
            with self._ready:
                stalled = (self.connected or self.local) and self._last is not None and (
                    time.monotonic() - self._last > STALL_SECONDS)
            if stalled:
                self.stop()
                return

    def _time(self) -> float | None:
        with self._ready:
            self._ready.wait_for(lambda: self.times or self._finished, 2)
            return self.times.popleft() if self.times else None

    def run(self):
        """Block until the phone disconnects or `stop` is called."""
        size = WIDTH * HEIGHT * 3
        index = 0
        try:
            while len(data := self.process.stdout.read(size)) == size:
                seconds = self._time()
                if self.rejected or seconds is None:
                    break
                with self._ready:
                    self.connected = True
                    self._last = None
                try:
                    self._on_frame(index, seconds, np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3))
                finally:
                    with self._ready:
                        self._last = time.monotonic()
                index += 1
        finally:
            self.stop()
            self.process.stdout.close()
            self._log.join(3)

    def stop(self):
        """Let FFmpeg close the recording, then make sure it is gone."""
        self._closed.set()
        with self._stop_lock:
            if self.process.stdin and not self.process.stdin.closed:
                try:
                    if self.process.poll() is None:
                        self.process.stdin.write(b'q\n')
                        self.process.stdin.flush()
                        self.process.wait(2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                finally:
                    try:
                        self.process.stdin.close()
                    except OSError:
                        pass
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()


class WindowsReceiver(Receiver):
    """Record a silent H.264 stream and timestamp the preview from the same input."""

    @staticmethod
    def source(device: CameraDevice, preferred: bool) -> list[str]:
        mode = ['-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', '30'] if preferred else []
        return ['-f', 'dshow', '-rtbufsize', '64M', *mode, '-i', 'video=' + device.address]

    def __init__(self, device: CameraDevice, target: Path | None, on_frame, *, preferred: bool):
        source = self.source(device, preferred)
        recording = ['-an', '-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency',
                     '-crf', '17', '-pix_fmt', 'yuv420p', '-g', '15', '-fps_mode', 'passthrough']
        self._start(target, on_frame, source, recording, local=True)


def frame_rate(times: list[float]) -> float:
    """The camera rate. The median ignores gaps left by dropped frames."""
    recent = np.diff(times[-600:])
    recent = recent[recent > 0]
    if not len(recent):
        return 30.
    # Millisecond stamps alternate 16 and 17 ms at 60 fps. Average the regular ones.
    step = np.median(recent)
    return float(1 / recent[np.abs(recent - step) <= max(.0015, .1 * step)].mean())


def finish_recording(part: Path, target: Path, times: list[float]):
    """Store the stream as an ordinary recording with a constant frame rate."""
    rate = frame_rate(times)
    steady = len(times) > 1 and float(np.diff(times).max()) < 1.6 / rate
    args = [encoder(), '-y', '-loglevel', 'error', '-nostdin', '-i', str(part), '-map', '0:v:0', '-an']
    # The analysis counts frames. Fill network gaps with repeated pictures so
    # the recording still runs in real time.
    args += ['-c', 'copy'] if steady else [
        '-fps_mode', 'cfr', '-r', f'{rate:.3f}', '-c:v', 'libx264', '-crf', '17',
        '-preset', 'veryfast', '-pix_fmt', 'yuv420p']
    run = subprocess.run([*args, '-movflags', '+faststart', str(target)], stdin=subprocess.DEVNULL,
                         capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if run.returncode or not target.is_file():
        target.unlink(missing_ok=True)
        raise ValueError('Could not store the live recording.')
