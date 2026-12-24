"""One decoded frame per preview frame, including on variable-rate phone recordings."""
from fractions import Fraction
from pathlib import Path
import subprocess
from threading import Event, Lock

import cv2

from ..core.encoding import encoder

_build = Lock()


def frames_match(path: Path, tail: int = 120) -> bool:
    """Check that the last frames decode where the header says they are.

    A clip trimmed on an iPhone keeps the frames before the cut in the file,
    marked as hidden. The header still counts them, and seeking by frame
    number then lands on the wrong picture.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        count = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        position = max(0, count - tail)
        if count < 1 or (position and not cap.set(cv2.CAP_PROP_POS_FRAMES, position)):
            return False
        while position <= count and cap.grab():
            position += 1
        return position == count
    finally:
        cap.release()


def _frame_clock(fps, filters=''):
    # Index each visible picture exactly once, regardless of the source timestamps.
    period = str(1 / Fraction(fps).limit_denominator(1_000_000))
    # FFmpeg 7 can omit the final duration. Each packet lasts one encoder tick.
    # Preserve both timestamps explicitly so reordered B-frames remain visible.
    return ['-vf', f'{filters}settb={period},setpts=N', '-enc_time_base', period,
            '-fps_mode', 'passthrough', '-bsf:v', 'setts=pts=PTS:dts=DTS:duration=1']


def normalise_video(source: Path, fps: float) -> Path:
    """Re-encode every shown frame at a constant rate, keeping the full size.

    Returns the new MP4, which replaces the source. Raises ValueError and
    leaves the source in place when the copy fails.
    """
    out = source.with_suffix('.mp4')
    part = source.with_name(source.stem + '.converting.mp4')
    args = [encoder(), '-loglevel', 'error', '-nostdin', '-y', '-xerror', '-err_detect', 'explode',
            '-i', str(source), '-map', '0:v:0', '-map_metadata', '-1', '-an', '-c:v', 'libx264', '-crf', '17',
            '-preset', 'veryfast', '-pix_fmt', 'yuv420p', *_frame_clock(fps),
            '-movflags', '+faststart', str(part)]
    try:
        run = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if run.returncode or not frames_match(part):
            raise ValueError('Cannot convert this recording.')
        source.unlink()
        part.replace(out)
        return out
    finally:
        part.unlink(missing_ok=True)


def preview_ready(source: Path, out: Path) -> bool:
    return out.is_file() and out.stat().st_mtime_ns >= source.stat().st_mtime_ns


def make_preview(source: Path, out: Path, meta: dict, stop: Event | None = None):
    with _build:
        if stop is not None and stop.is_set():
            raise ValueError('Preview cancelled')
        # Another request may have finished encoding while we waited.
        if preview_ready(source, out):
            return out
        part = out.with_suffix('.building.mp4')
        fps = meta['fps']
        try:
            # Discard audio/metadata. Each frame is indexed by the tracker, not by phone PTS.
            filters = "scale='min(1920,iw)':-2:force_divisible_by=2,setsar=1,"
            args = [encoder(), '-loglevel', 'error', '-nostdin', '-y', '-i', str(source),
                    '-map', '0:v:0', '-map_metadata', '-1', '-an', *_frame_clock(fps, filters),
                    '-c:v', 'libx264', '-threads', '4', '-pix_fmt', 'yuv420p', '-crf', '17',
                    '-preset', 'veryfast', '-g', '15',
                    '-movflags', '+faststart', str(part)]
            # The desktop window can close before a long encode finishes.
            # Reap the encoder before removing its partial file on Windows.
            with subprocess.Popen(args, stdin=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as run:
                while True:
                    try:
                        code = run.wait(timeout=.2 if stop is not None else None)
                        break
                    except subprocess.TimeoutExpired:
                        if stop is not None and stop.is_set():
                            run.kill()
                            raise ValueError('Preview cancelled')
                if code:
                    raise ValueError('Preview encoding failed')
            cap = cv2.VideoCapture(str(part))
            try:
                if (not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != meta['frames']
                        or abs(cap.get(cv2.CAP_PROP_FPS) - fps) * meta['duration'] > .25):
                    raise ValueError('Preview timing does not match the source')
            finally:
                cap.release()
            part.replace(out)
            return out
        finally:
            part.unlink(missing_ok=True)
