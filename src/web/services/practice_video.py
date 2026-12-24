"""Resolve practice previews and lap recordings on the capture clock."""

from math import isclose
import re

from ...live.clips import Clips
from .activity_catalogue import NotFound, RecordingView
from .media import video_metadata

# Clips rounds each input timestamp onto the writer's regular frame clock.
_FRAME = 1 / Clips.fps + 1e-9
SAVED_CLIPS = "SELECT run, name, started FROM practice_clips WHERE session=? AND state='saved'"
_SAVED = SAVED_CLIPS + " AND run=?"


def clip_file(folder, name):
    if not re.fullmatch(r'[0-9a-f]{16}_Practice\.mp4', name) or folder.is_symlink():
        return None
    path = folder / name
    return path if not path.is_symlink() and path.is_file() else None


def preview_sample(db, session, run, stint):
    """A preview needs the saved clip journal even when no whole-file view is linked."""
    # Keep clips outermost so a data-only Run never scans the Stint's positions.
    row = db.execute(f"""WITH sample AS (
        SELECT at, x, y, width, height FROM positions WHERE stint=? ORDER BY width*height DESC, at LIMIT 1)
        SELECT name, at-started, x, y, width, height FROM ({_SAVED}) CROSS JOIN sample
        WHERE started<=at ORDER BY started DESC LIMIT 1""", (stint, session, run)).fetchone()
    if row:
        return row[0], round(row[1] * Clips.fps), row[2:]


def linked(db, workspace, session, run, start, end):
    """Read only generated, whole-file bindings from this visible Run's snapshot."""
    # Reject ambiguous links before checking whether their files are available.
    rows = db.execute(f"""WITH whole AS (
        SELECT min(id) AS id, asset_id FROM visible_sources WHERE run=? AND kind='video'
          AND start_frame IS NULL AND end_frame IS NULL AND offset_s IS NULL
        GROUP BY asset_id HAVING count(*)=1)
        SELECT v.*, c.started FROM whole
        JOIN recording_views v ON v.id=whole.id AND v.asset_id=whole.asset_id
        JOIN ({_SAVED}) c ON c.name=v.name
        WHERE v.first=0 AND c.started>? AND c.started<?
        ORDER BY c.started, v.id""",
        (run, session, run, start - Clips.seconds - _FRAME, end))
    clips = []
    for row in rows:
        fields = dict(row)
        at = fields.pop('started')
        view = RecordingView(**fields)
        if (re.fullmatch(r'[0-9a-f]{24}', view.id)
                and view.asset_id == workspace.store.asset_id(view.name)):
            clips.append((at, view))
    return clips


def _verified(folder, clips, start):
    for at, view in clips:
        path = clip_file(folder, view.name)
        if not view.available(path):
            continue
        try:
            meta = video_metadata(path)
        except ValueError:
            continue
        if (view.last != meta['frames'] - 1 or not isclose(meta['fps'], Clips.fps, rel_tol=1e-5)
                or at + meta['duration'] <= start):
            continue
        yield at, meta['duration'], view


def playback(home, clips, start, end, source=None):
    """Use the same eligibility checks on every manifest and media request."""
    folder = home / 'videos'
    videos = list(_verified(folder, clips, start))
    parts = []
    previous_end = cursor = start
    complete = True
    for index, (at, duration, view) in enumerate(videos):
        # Sub-frame overlaps are normal on rotation. Larger collisions have
        # no unique mapping to the lap, so neither source may be served.
        until = at + duration
        overlap = index > 0 and at < previous_end - _FRAME
        previous_end = max(previous_end, until)
        if overlap or (index + 1 < len(videos) and videos[index + 1][0] < until - _FRAME):
            complete = False
            continue
        left = max(cursor, at)
        right = min(end, until)
        if left >= right:
            continue
        if source == view.id:
            return folder / view.name
        if left > cursor + _FRAME:
            complete = False
        parts.append(dict(source=view.id, start=left - at, end=min(duration, end - at), offset=left - start))
        cursor = right
    if source is not None:
        raise NotFound('Lap video not found.')
    return dict(parts=parts, complete=bool(parts) and complete and cursor >= end - _FRAME)
