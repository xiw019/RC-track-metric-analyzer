from __future__ import annotations

from . import media


def restore_prefix(old, result, frame):
    video_id = result['video']['id']
    meta = result['video']
    if (
        len(old['cars']) != 1
        or len(result['cars']) != 1
        or not old['start_frame'] < frame < media.tracked_range(old)[1]
        or old['video']['id'] != video_id
        or old['video']['frames'] != meta['frames']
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
