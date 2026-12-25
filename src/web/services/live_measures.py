"""Sectors, missed frames and G of a Live Run, from its saved positions.

A Live capture has uneven capture times. The positions of a lap are placed on even
frames first, and then the functions that measure a recording measure them.
"""
import json

import numpy as np

from ...analysis import metrics
from ...live.track import floor_metres

PAD = .5    # s. The G window needs positions on both sides of a reading.


class LiveMeasures:
    """The measured laps of one capture. Laps align only within one camera view.

    While cars drive, laps use the reference of their view, so a lap costs the same in
    a long Run. align compares every lap with the fastest one, as a recording does.
    """

    def __init__(self):
        self.views = {}      # view: {(stint, lap number): (lap, series)}
        self.reference = {}  # view: key of the lap that the others align with
        self.until = {}      # stint: capture time up to which G is measured

    def _samples(self, db, stint, start, end):
        row = db.execute('SELECT projection FROM stints WHERE id=?', (stint,)).fetchone()
        projection = json.loads(row[0]) if row[0] else {}
        rows = db.execute("""SELECT at, x+width/2, y+height/2 FROM positions
            WHERE stint=? AND at BETWEEN ? AND ? ORDER BY at""", (stint, start, end)).fetchall()
        floor = floor_metres([row[1:] for row in rows], projection) if rows else None
        samples, fps = metrics.even_samples([row[0] for row in rows], floor)
        if floor:
            metrics.measure(samples, fps, lambda sample, _: sample['world'], True)
            metrics.acceleration(samples, fps)
        return projection.get('id'), samples, fps

    def peak_g(self, db, stint, end, start=float('inf'), *, lap=None):
        """G since the last call. With a lap, also save its sectors and missed frames."""
        since = self.until.get(stint, float('-inf'))
        view, samples, fps = self._samples(db, stint, min(start, since) - PAD, end + PAD)
        self.until[stint] = end
        if lap:
            self._add(db, view, samples, fps, (stint, lap), start, end)
        return metrics.held([s.get('g_total') for s in samples], [s['frame'] for s in samples], fps)

    def _add(self, db, view, samples, fps, key, start, end):
        lap = dict(lap_number=key[1], lap_time=end - start, start_frame=int(np.ceil(start * fps)),
                   end_frame=int(np.ceil(end * fps)))
        inside = [s for s in samples if lap['start_frame'] <= s['frame'] < lap['end_frame']]
        db.execute('UPDATE passages SET missed=? WHERE stint=? AND number=?',
                   (sum(not s['observed'] for s in inside), *key))
        series = metrics.lap_series(samples, lap)
        if series is None or view is None:
            return
        laps = self.views.setdefault(view, {})
        laps[key] = lap, series
        reference = self.reference.get(view)
        if reference and laps[reference][0]['lap_time'] <= lap['lap_time'] * metrics.CLEAN:
            self._save(db, {reference: laps[reference], key: laps[key]}, reference, [key])
        else:
            # The first lap, or the reference lap contained a mistake.
            self.reference[view] = self._save(db, laps, None, laps)

    def _save(self, db, laps, reference, keys):
        found = metrics.align_laps(laps, reference)
        if not found:
            return None
        db.executemany('UPDATE passages SET sectors=? WHERE stint=? AND number=?',
                       [(json.dumps(found['laps'][key]['sectors']) if key in found['laps'] else None, *key)
                        for key in keys])
        db.execute('UPDATE practice_runs SET length=? WHERE id=(SELECT run FROM stints WHERE id=?)',
                   (found['length'], next(iter(keys))[0]))
        return found['reference']

    def align(self, db):
        """Return the Stints whose sectors now come from the fastest lap of their view."""
        for laps in self.views.values():
            self._save(db, laps, None, laps)
        return {stint for laps in self.views.values() for stint, _ in laps}

    def retime(self, db, stint, laps):
        """Another line replaces every lap of this Stint. Its passages are already saved."""
        for view in self.views.values():
            for key in [key for key in view if key[0] == stint]:
                del view[key]
        self.reference = {view: key for view, key in self.reference.items() if key in self.views[view]}
        peaks = [self.peak_g(db, stint, lap.at, lap.at - lap.duration, lap=n) for n, lap in enumerate(laps, 1)]
        return max((peak for peak in peaks if peak is not None), default=None)
