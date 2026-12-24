"""Distinguish a recording's presented frames from samples hidden by an edit list."""
from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import subprocess
from threading import Event, Lock
from time import monotonic
from typing import NamedTuple

import cv2

from .encoding import encoder

_EDIT_LIST_FORMATS = ('.mp4', '.mov')
_PROBE_SECONDS = 90


class _Video(NamedTuple):
    reported: int
    frames: int
    fps: float
    width: int
    height: int


_cache = OrderedDict()
_cache_lock = Lock()


def _run_probe(args, cancel):
    options = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if cancel is None:
        return subprocess.run(args, timeout=_PROBE_SECONDS, **options)
    if cancel.is_set():
        return None
    with subprocess.Popen(args, **options) as proc:
        deadline = monotonic() + _PROBE_SECONDS
        try:
            while not cancel.is_set() and monotonic() < deadline:
                try:
                    out, err = proc.communicate(timeout=0.1)
                    return subprocess.CompletedProcess(args, proc.returncode, out, err)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.returncode is None:
                proc.kill()
                proc.communicate()
    return None


def _ffmpeg_count(path, *, ignore_edits=False, cancel=None):
    """Count presented pictures, or all original packets without decoding them twice."""
    args = ['-v', 'error', '-nostdin', '-xerror', '-err_detect', 'explode']
    if ignore_edits:
        args += ['-ignore_editlist', '1']
    args += ['-i', str(path), '-map', '0:v:0']
    if ignore_edits:
        args += ['-c:v', 'copy']
    args += ['-fps_mode', 'passthrough', '-progress', 'pipe:1', '-f', 'null', '-']
    try:
        run = _run_probe([encoder(), *args], cancel)
        if run is None or run.returncode or run.stderr.strip():
            return None
        # A partial progress block is not evidence of a clean end of stream.
        final = run.stdout.rsplit(b'progress=continue', 1)[-1].strip().splitlines()
        if final and final[-1] == b'progress=end':
            fields = dict(line.split(b'=', 1) for line in final)
            return int(fields[b'frame'])
    except (OSError, subprocess.SubprocessError, KeyError, ValueError):
        return None
    return None


def _visible_frames(path, cap, reported, cancel):
    if path.suffix.lower() not in _EDIT_LIST_FORMATS:
        return reported
    if cap.set(cv2.CAP_PROP_POS_FRAMES, reported - 1) and cap.grab():
        return reported
    # A failed seek alone may mean corruption. Do not silently truncate a bad
    # recording or make an otherwise readable early range depend on FFmpeg.
    shown = _ffmpeg_count(path, cancel=cancel)
    if shown is None or not 0 < shown < reported:
        return None
    if _ffmpeg_count(path, ignore_edits=True, cancel=cancel) != reported:
        return None
    if cap.set(cv2.CAP_PROP_POS_FRAMES, shown - 1) and cap.grab() and not cap.grab():
        return shown
    return None


def _version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _probe(path, version, cancel):
    # Share verified evidence across jobs, never their cancellation events.
    key = path, version
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Cannot decode this recording.')
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if count < 1 or fps <= 0 or min(width, height) < 1 or not all(map(math.isfinite, (count, fps, width, height))):
            raise ValueError('Recording has invalid timing or dimensions.')
        try:
            frames = _visible_frames(path, cap, int(count), cancel)
        except cv2.error:
            frames = None
    finally:
        cap.release()
    if _version(path) != version:
        raise ValueError('Cannot decode this recording.')
    info = _Video(int(count), frames or int(count), fps, int(width), int(height))
    if frames is not None:
        with _cache_lock:
            _cache[key] = info
            if len(_cache) > 128:
                _cache.popitem(last=False)
    return info


def _video(path, cancel=None):
    path = Path(path).absolute()
    try:
        return _probe(path, _version(path), cancel)
    except (OSError, cv2.error) as exc:
        raise ValueError('Cannot decode this recording.') from exc


def reported_frames(path: Path) -> int:
    return _video(path).reported


def video_metadata(path: Path, *, cancel: Event | None = None) -> dict:
    info = _video(path, cancel)
    return dict(frames=info.frames, fps=info.fps, width=info.width, height=info.height,
                duration=info.frames / info.fps)


def validate_recording(path, cap, expected, cancel: Event | None = None):
    """Accept header or verified visible counts without seeking the caller's decoder. None means cancelled."""
    if cancel is not None and cancel.is_set():
        return None
    width = round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    for key, value in (('width', width), ('height', height)):
        if value and expected.get(key) and expected[key] != value:
            raise ValueError(f'Recording and tracking {key} do not match.')
    count = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = expected.get('frames')
    if not count or not frames or frames == count:
        return width, height
    if 0 < frames < count and Path(path).suffix.lower() in _EDIT_LIST_FORMATS:
        info = _video(path, cancel)
        if cancel is not None and cancel.is_set():
            return None
        if (info.reported, info.frames, info.width, info.height) == (count, frames, width, height):
            return width, height
    raise ValueError('Recording and tracking frames do not match.')
