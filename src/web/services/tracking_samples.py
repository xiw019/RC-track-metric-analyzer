from __future__ import annotations

from ...core.traffic import TrafficTracker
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


def record_association(result, joint, car_count, learn_appearance):
    traffic = isinstance(joint, TrafficTracker)
    result['association'] = {'high': joint.high_matches, 'low': joint.low_matches}
    if joint.reid_stats:
        result['association']['reid'] = joint.reid_stats
    if car_count > 1:
        status = joint.appearance_status if traffic else ('unavailable' if learn_appearance else 'off')
        result['association']['appearance_status'] = status
        if status == 'active':
            result['association']['appearance_returns'] = joint.returns
    if isinstance(joint, TrafficTracker):
        result['association']['merges'] = [joint.merges, joint.releases]
