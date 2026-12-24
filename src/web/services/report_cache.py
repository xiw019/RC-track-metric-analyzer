"""Keep a bounded set of serialized reports for one Studio instance."""

from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from .recording_store import Recording, ReportSource, ReportVersions
from .report_projection import MOTION_FILE, ProjectionFiles, alignment_stamp, file_digest


class Revision(NamedTuple):
    versions: ReportVersions
    products: ProjectionFiles | None = None
    saved_motion: str | None = None


def revision(source: ReportSource, versions: ReportVersions | None) -> Revision | None:
    """Only probe derived geometry here. The reader already pinned the inputs."""
    if not versions or versions.tracks == 'none':
        return None
    folder = source.folder
    try:
        if not (folder / 'calibration.json').is_file():
            return Revision(versions)
        if not isinstance(source, Recording):
            return Revision(versions, saved_motion=source.artifact_version(MOTION_FILE))
        motion = file_digest(folder / MOTION_FILE)
        return Revision(versions, ProjectionFiles(motion, *alignment_stamp(folder)))
    except OSError:
        # A cache probe must never replace normal errors or prevent a repair.
        return None


class _Entry(NamedTuple):
    revision: tuple
    body: bytes
    preview: Path | None


class ReportCache:
    def __init__(self, max_bytes: int = 32 * 1024 * 1024, max_entries: int = 16):
        self._max_bytes = max_bytes
        self._max_entries = max_entries
        self._entries: OrderedDict[ReportSource, _Entry] = OrderedDict()
        self._size = 0
        self._lock = Lock()

    def get(self, source: ReportSource, revision: tuple) -> bytes | None:
        with self._lock:
            entry = self._entries.get(source)
            if entry is None or entry.revision != revision:
                return None
            self._entries.move_to_end(source)
        # Overhead images may be evicted independently of the report.
        if entry.preview is not None and not entry.preview.is_file():
            return None
        return entry.body

    def remember(self, source: ReportSource, before: Revision | None, after: Revision | None,
                 products: ProjectionFiles | None, report: dict, body: bytes) -> None:
        if not before or 'bird_error' in report or (before.products and not products):
            return
        # Match the files actually published, not arbitrary replacements
        # written between projection and JSON serialization.
        expected = before._replace(products=products)
        if after != expected:
            return
        preview = None
        if products:
            image = report['bird']['image'].rsplit('/', 1)[-1]
            preview = source.folder / ('bird-' + image)
        self.put(source, expected, body, preview)

    def put(self, source: ReportSource, revision: tuple, body: bytes, preview: Path | None = None) -> None:
        with self._lock:
            previous = self._entries.pop(source, None)
            if previous is not None:
                self._size -= len(previous.body)
            if len(body) > self._max_bytes or self._max_entries < 1:
                return
            while len(self._entries) >= self._max_entries or self._size + len(body) > self._max_bytes:
                _, oldest = self._entries.popitem(last=False)
                self._size -= len(oldest.body)
            self._entries[source] = _Entry(revision, bytes(body), preview)
            self._size += len(body)
