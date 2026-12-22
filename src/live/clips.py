"""Bounded JPEG lead buffer and independently playable practice clips."""

from __future__ import annotations

from collections import deque
import subprocess
import threading
import time

from ..web.preview import encoder


class Clips:
    seconds = 120
    fps = 30

    def __init__(self, store, policy):
        self.store = store
        self.policy = policy
        self.lead = deque(maxlen=90)
        self.writer = None
        self.saved = 0

    def frame(self, at, jpeg, run):
        if self.policy == 'data':
            return
        if self.writer and (self.run != run or at - self.start >= self.seconds
                            or at < self.latest_at or at - self.latest_at > 2):
            self.close()
        if not run and self.policy == 'activity':
            self.lead.append((at, jpeg))
            while at - self.lead[0][0] > 2:
                self.lead.popleft()
            return
        if not self.writer:
            self.run = run
            self.start = self.lead[0][0] if self.lead else at
            self.frames = 0
            self.target = self.store.reserve(run, self.start)
            self.partial = self.target.with_suffix('.partial')
            self.writer = subprocess.Popen([
                encoder(), '-nostdin', '-loglevel', 'error', '-n', '-f', 'mjpeg', '-r', str(self.fps),
                '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency',
                '-pix_fmt', 'yuv420p', '-g', str(self.fps), '-movflags', '+frag_keyframe+empty_moov',
                '-f', 'mp4', str(self.partial)], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.progress = time.monotonic()
            self.done = threading.Event()
            threading.Thread(target=self._watch, args=(self.writer, self.done), daemon=True).start()
            while self.lead:
                self._write(*self.lead.popleft())
        self._write(at, jpeg)

    def _watch(self, writer, done):
        # A blocked pipe must never hold the camera lease indefinitely.
        while not done.wait(1):
            if time.monotonic() - self.progress > 15:
                if writer.poll() is None:
                    writer.kill()
                return

    def _write(self, at, jpeg):
        self.latest_at = at
        # Replay runs on a regular clock. Timing uses original capture timestamps.
        target = round((at - self.start) * self.fps)
        while self.frames <= target:
            self.writer.stdin.write(jpeg)
            self.frames += 1
        self.progress = time.monotonic()
        self.latest = jpeg

    def close(self):
        if not self.writer:
            return
        writer = self.writer
        self.writer = None
        try:
            if self.frames == 1:
                writer.stdin.write(self.latest)
            writer.stdin.close()
            if writer.wait(timeout=10):
                raise OSError('Could not encode practice video.')
        finally:
            self.done.set()
            if writer.poll() is None:
                writer.kill()
                writer.wait()
            writer.stdin.close()
        self.partial.rename(self.target)
        self.store.publish(self.target.name, self.run)
        self.saved += 1
