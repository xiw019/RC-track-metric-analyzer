from __future__ import annotations

from ...core.traffic import TrafficTracker
from . import media


def sample(row, index):
    return {
        'frame': index,
        'x': row.point[0],
        'y': row.point[1],
        'bbox': list(row.bbox),
        'state': row.state,
        'observed': row.observed,
    }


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


def append_samples(result, rows, index, first, joint, motion):
    elapsed = index - first
    for i, earlier in getattr(joint, 'revisions', {}).items():
        # A car identified on appearance: its body was already in
        # view for a few frames. Fill those frames in.
        samples = result['cars'][i]['samples']
        base = len(samples) - elapsed  # samples[base+e] is elapsed frame e
        for row in earlier:
            if 0 < row.frame_idx < elapsed and not samples[base + row.frame_idx]['observed']:
                samples[base + row.frame_idx] = sample(row, first + row.frame_idx)
    if getattr(joint, 'revisions', None):
        joint.revisions.clear()
    for i, (car, row) in enumerate(zip(result['cars'], rows)):
        if motion and motion.confirmed is not None:
            car['samples'][-1] = sample(motion.confirmed, index - 1)
        car['samples'].append(sample(row, index))
        if joint and i in joint.reid_hits:
            car['samples'][-1]['reidentified'] = True
