"""Read committed timing data independently of the capture worker."""

import json
import math

import numpy as np

from ...analysis.metrics import LIVE_GAP, Chord, floor_points
from . import practice_video
from .activity_catalogue import VISIBLE_RUNS, NotFound


class RunAnalysis:
    def __init__(self, workspace, session, run):
        self.workspace = workspace
        self.catalogue = workspace.catalogue
        self.session = session
        self.run = run

    def _check(self, db):
        if db is not None:
            row = db.execute(f"""SELECT u.name, r.reason FROM {VISIBLE_RUNS}
                WHERE r.session=? AND r.id=?""",
                             (self.session, self.run)).fetchone()
            if row:
                return row
        raise NotFound('Run not found.')

    def summary(self, after=0):
        with self.catalogue.transaction() as db:
            run = self._check(db)
            entries = db.execute("""SELECT s.id, s.vehicle, s.reason, v.name FROM stints s
                LEFT JOIN practice_entries e ON e.session=? AND e.number=s.vehicle
                LEFT JOIN practice_vehicles v ON v.id=e.vehicle_id
                WHERE s.run=? ORDER BY s.rowid""", (self.session, self.run)).fetchall()
            laps = db.execute("""SELECT p.rowid AS cursor, p.stint, p.number, p.duration
                FROM passages p JOIN stints s ON s.id=p.stint
                WHERE s.run=? AND p.rowid>? ORDER BY p.rowid LIMIT 500""",
                              (self.run, after)).fetchall()
        vehicles = []
        for stint, number, reason, name in entries:
            entry = dict(id=stint, vehicle=number, reason=reason)
            if name is not None:
                entry['name'] = name
            vehicles.append(entry)
        return dict(name=run['name'], reason=run['reason'], entries=vehicles,
                    laps=[dict(lap) for lap in laps], more=len(laps) == 500)

    def _lap(self, db, stint, number):
        self._check(db)
        if not 1 <= number < 2**63:
            raise NotFound('Lap not found.')
        lap = db.execute("""SELECT p.at, p.duration FROM passages p JOIN stints s ON s.id=p.stint
            WHERE s.run=? AND s.id=? AND p.number=?""", (self.run, stint, number)).fetchone()
        if not lap:
            raise NotFound('Lap not found.')
        return lap['at'] - lap['duration'], lap['at']

    def video(self, stint, number, source=None):
        with self.catalogue.transaction() as db:
            start, end = self._lap(db, stint, number)
            clips = practice_video.linked(db, self.workspace, self.session, self.run, start, end)
        # File verification and media probes must not hold the catalogue transaction.
        return practice_video.playback(self.workspace.home, clips, start, end, source)

    def trace(self, stint, number):
        with self.catalogue.transaction() as db:
            start, end = self._lap(db, stint, number)
            row = db.execute('SELECT projection FROM live_geometry WHERE stint=?', (stint,)).fetchone()
            geometry = json.loads(row[0]) if row else None
            rows = db.execute("""SELECT at, x+width/2, y+height/2 FROM positions
                WHERE stint=? AND at BETWEEN ? AND ? ORDER BY at LIMIT 36001""",
                              (stint, start, end)).fetchall()
        if len(rows) > 36000:
            return dict(points=[], limited=True)
        return lap_trace(rows, start, geometry)


def lap_trace(rows, start, geometry):
    """Use capture timestamps. Never infer physical speed from unscaled pixels."""
    if not rows:
        return dict(points=[])
    xy = np.float64([row[1:] for row in rows])
    calibrated = geometry and 'matrix' in geometry
    if calibrated:
        xy = floor_points(xy, geometry['matrix'], geometry['lens'])
    scale = geometry['ppm'] if calibrated else 1
    chord = Chord(LIVE_GAP)
    points = []
    step = max(1, math.ceil(len(rows) / 600))
    for i, row in enumerate(rows):
        speed, _ = chord.push(row[0], xy[i] / scale)
        first = len(chord.window) == 1
        if i % step and i != len(rows)-1 and not first:
            continue
        points.append([round(row[0]-start, 4), round(speed, 3) if calibrated and speed is not None else None,
                       *xy[i].round(2).tolist(), first])
    return dict(points=points, view=geometry and geometry['id'],
                width=geometry['width'] if geometry else 1280,
                height=geometry['height'] if geometry else 720,
                area=geometry['area'] if geometry else [], finish=geometry['finish'] if geometry else [])
