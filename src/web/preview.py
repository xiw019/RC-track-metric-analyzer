"""One decoded frame per preview frame, including on variable-rate phone recordings."""
import os
from pathlib import Path
import shutil
import subprocess
from threading import Lock

import cv2

_build = Lock()


def encoder():
    executable = os.getenv('RC_FFMPEG') or shutil.which('ffmpeg')
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        # Also support a base Anaconda installation alongside a tracking environment.
        folder = Path.home() / 'anaconda3/Lib/site-packages/imageio_ffmpeg/binaries'
        return str(next(folder.glob('ffmpeg-*.exe'), 'ffmpeg'))


def preview_ready(source: Path, out: Path) -> bool:
    return out.is_file() and out.stat().st_mtime_ns >= source.stat().st_mtime_ns


def make_preview(source: Path, out: Path, meta: dict):
    with _build:
        # Another request may have finished encoding while we waited.
        if preview_ready(source, out):
            return out
        part = out.with_suffix('.building.mp4')
        fps = meta['fps']
        try:
            # Discard audio/metadata. Each frame is indexed by the tracker, not by phone PTS.
            filters = f"scale='min(1920,iw)':-2:force_divisible_by=2,setsar=1,settb=AVTB,setpts=N/({fps}*TB)"
            args = [encoder(), '-loglevel', 'error', '-nostdin', '-y', '-i', str(source),
                    '-map', '0:v:0', '-map_metadata', '-1', '-an', '-vf', filters,
                    '-c:v', 'libx264', '-threads', '4', '-pix_fmt', 'yuv420p', '-crf', '17',
                    '-preset', 'veryfast', '-g', '15', '-r', str(fps), '-fps_mode', 'cfr',
                    '-movflags', '+faststart', str(part)]
            run = subprocess.run(args, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if run.returncode:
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
