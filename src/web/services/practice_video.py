"""Map a measured lap to verified original practice recordings on the capture clock."""

from collections import Counter
import json
from math import isclose
import re

from ...live.clips import Clips
from .activity_catalogue import NotFound, RecordingView, has_table
from .media import video_metadata

# Clips rounds each input timestamp onto the writer's regular frame clock.
_FRAME = 1 / Clips.fps + 1e-9


def linked(db, workspace, session, run, start, end):
    """Read only generated, whole-file bindings from this visible Run's snapshot."""
    links = [s for s in run['sources'] if s.get('kind') == 'video'
             and s.get('start_frame') is None and s.get('end_frame') is None
             and s.get('offset_s') is None]
    if not links or not has_table(db, 'practice_clips') or not has_table(db, 'recording_views'):
        return []
    counts = Counter(s['asset_id'] for s in links)
    assets = {s['id']: s['asset_id'] for s in links if counts[s['asset_id']] == 1}
    rows = db.execute("""SELECT v.*, c.started FROM recording_views v
        JOIN practice_clips c ON c.name=v.name
        WHERE v.id IN (SELECT value FROM json_each(?)) AND v.first=0
          AND c.session=? AND c.run=? AND c.state='saved' AND c.started>? AND c.started<?
        ORDER BY c.started, v.id""",
        (json.dumps(list(assets)), session, run['id'], start - Clips.seconds - _FRAME, end))
    clips = []
    for row in rows:
        fields = dict(row)
        at = fields.pop('started')
        view = RecordingView(**fields)
        if (re.fullmatch(r'[0-9a-f]{16}_Practice\.mp4', view.name)
                and re.fullmatch(r'[0-9a-f]{24}', view.id)
                and assets[view.id] == view.asset_id == workspace.store.asset_id(view.name)):
            clips.append((at, view))
    return clips


def _verified(folder, clips, start):
    for at, view in clips:
        path = folder / view.name
        if path.is_symlink() or not path.is_file() or not view.available(path):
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
    videos = [] if folder.is_symlink() else list(_verified(folder, clips, start))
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
