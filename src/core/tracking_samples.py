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


def append_samples(result, rows, index, first, changes, confirmed):
    elapsed = index - first
    revisions = getattr(changes, 'revisions', None)
    for i, earlier in revisions.items() if revisions else ():
        # A car identified on appearance: its body was already in
        # view for a few frames. Fill those frames in.
        samples = result['cars'][i]['samples']
        base = len(samples) - elapsed  # samples[base+e] is elapsed frame e
        for row in earlier:
            if 0 < row.frame_idx < elapsed and not samples[base + row.frame_idx]['observed']:
                samples[base + row.frame_idx] = sample(row, first + row.frame_idx)
    if revisions:
        revisions.clear()
    for i, (car, row) in enumerate(zip(result['cars'], rows, strict=True)):
        if confirmed is not None and not car['samples'][-1]['observed']:
            car['samples'][-1] = sample(confirmed, index - 1)
        car['samples'].append(sample(row, index))
        if changes is not None and i in changes.reid_hits:
            car['samples'][-1]['reidentified'] = True
