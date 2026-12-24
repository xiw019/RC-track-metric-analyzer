"""Locate the video encoder shared by preview and capture."""
import os
from pathlib import Path
import shutil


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
