"""Enumerate local video inputs through the Windows FFmpeg runtime."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
import subprocess
import sys

from ..core.encoding import encoder


@dataclass(frozen=True)
class CameraDevice:
    name: str
    address: str

    @property
    def id(self) -> str:
        return hashlib.sha256(self.address.encode()).hexdigest()


def parse_devices(output: str) -> list[CameraDevice]:
    """Pair each video label with its unique DirectShow alternative name."""
    devices = []
    label = None
    for line in output.splitlines():
        item = re.search(r'\] "(.*)" \((video|audio|none)\)\s*$', line)
        if item:
            label = item[1] if item[2] == 'video' else None
        elif label and (match := re.search(r'Alternative name "(.+)"\s*$', line)):
            devices.append(CameraDevice(label, match[1]))
            label = None
    return devices


def cameras() -> list[CameraDevice]:
    if sys.platform != 'win32':
        return []
    try:
        # Device listing deliberately exits with a nonzero status after probing.
        result = subprocess.run(
            [encoder(), '-hide_banner', '-list_devices', 'true', '-f', 'dshow', '-i', 'dummy'],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=8,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OSError('Could not list Windows cameras. Try refreshing.') from exc
    return parse_devices(result.stderr.decode('utf8', 'replace'))
