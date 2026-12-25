"""Locate the video encoder shared by preview and capture."""
import os
import shutil


def encoder():
    executable = os.getenv('RC_FFMPEG') or shutil.which('ffmpeg')
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return 'ffmpeg'
