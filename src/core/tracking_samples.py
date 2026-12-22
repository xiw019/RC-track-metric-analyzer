"""Adapt tracker outputs to source-frame samples and apply late observations."""
from __future__ import annotations


def sample(row, index):
    return {
        'frame': index,
        'x': row.point[0],
        'y': row.point[1],
        'bbox': list(row.bbox),
        'state': row.state,
        'observed': row.observed,
    }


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
