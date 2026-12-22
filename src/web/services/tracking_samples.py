from __future__ import annotations

from ...core.video_frames import reported_frames
from . import media


def _same_frame_count(saved, current, path):
    if saved['frames'] == current['frames']:
        return True
    # Results saved before edit-list verification carry the larger container count.
    return (path is not None and saved['frames'] > current['frames']
            and all(saved.get(k) == current[k] for k in ('width', 'height', 'fps'))
            and saved['frames'] == reported_frames(path))


def restore_prefix(old, result, frame, *, path=None):
    video_id = result['video']['id']
    meta = result['video']
    if (
        len(old['cars']) != 1
        or len(result['cars']) != 1
        or not old['start_frame'] < frame < media.tracked_range(old)[1]
        or old['video']['id'] != video_id
        or not _same_frame_count(old['video'], meta, path)
    ):
        raise ValueError('To resume tracking, select one car in the same video.')
    old_car = old['cars'][0]
    prefix = old_car['samples'][: frame - old['start_frame']]
    if not prefix or prefix[-1]['frame'] != frame - 1:
        raise ValueError('Tracking cannot resume because the saved track has a gap.')
    current = result['cars'][0]
    current['samples'][0]['state'] = 'corrected'
    current.update(
        id=old_car['id'], name=old_car['name'], bbox=old_car['bbox'], samples=prefix + current['samples']
    )
    result['start_frame'] = old['start_frame']
    result['corrected_frame'] = frame
