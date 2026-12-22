"""Read committed timing data independently of the capture worker."""

import json
import math

import cv2
import numpy as np

from . import practice_video
from .activity_catalogue import NotFound, has_table
from .vehicle_library import run_names


class RunAnalysis:
    def __init__(self, workspace, session, run):
        self.workspace = workspace
        self.catalogue = workspace.catalogue
        self.session = session
        self.run = run

    def _check(self, db):
        if has_table(db, 'practice_runs'):
            row = db.execute("""SELECT a.body, r.reason FROM activities a
                JOIN practice_runs r ON r.session=a.id WHERE a.id=? AND r.id=?""",
                             (self.session, self.run)).fetchone()
            if row:
                for run in json.loads(row['body'])['runs']:
                    if run['id'] == self.run:
                        return run, row['reason']
        raise NotFound('Run not found.')

    def summary(self, after=0):
        with self.catalogue.transaction() as db:
            run, reason = self._check(db)
            names = run_names(db, self.session)
            entries = db.execute("""SELECT id, vehicle, reason FROM stints
                WHERE run=? ORDER BY rowid""", (self.run,)).fetchall()
            laps = db.execute("""SELECT p.rowid AS cursor, p.stint, p.number, p.duration
                FROM passages p JOIN stints s ON s.id=p.stint
                WHERE s.run=? AND p.rowid>? ORDER BY p.rowid LIMIT 500""",
                              (self.run, after)).fetchall()
        return dict(name=run['name'], reason=reason, entries=[dict(s, name=names[s['vehicle']]) if s['vehicle'] in names else dict(s) for s in entries],
                    laps=[dict(lap) for lap in laps], more=len(laps) == 500)

    def _lap(self, db, stint, number):
        run, _ = self._check(db)
        if not 1 <= number < 2**63:
            raise NotFound('Lap not found.')
        lap = db.execute("""SELECT p.at, p.duration FROM passages p JOIN stints s ON s.id=p.stint
            WHERE s.run=? AND s.id=? AND p.number=?""", (self.run, stint, number)).fetchone()
        if not lap:
            raise NotFound('Lap not found.')
        return run, lap['at'] - lap['duration'], lap['at']

    def video(self, stint, number, source=None):
        with self.catalogue.transaction() as db:
            run, start, end = self._lap(db, stint, number)
            clips = practice_video.linked(db, self.workspace, self.session, run, start, end)
        # File verification and media probes must not hold the catalogue transaction.
        return practice_video.playback(self.workspace.home, clips, start, end, source)

    def trace(self, stint, number):
        with self.catalogue.transaction() as db:
            _, start, end = self._lap(db, stint, number)
            geometry = None
            if has_table(db, 'live_geometry'):
                row = db.execute('SELECT projection FROM live_geometry WHERE stint=?', (stint,)).fetchone()
                if row:
                    geometry = json.loads(row[0])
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
    values = np.float64(rows)
    xy = np.ascontiguousarray(values[:, 1:].reshape(-1, 1, 2))
    calibrated = geometry and 'matrix' in geometry
    if calibrated:
        lens = geometry['lens']
        if lens:
            k = np.float64(lens['K'])
            xy = cv2.undistortPoints(xy, k, np.float64(lens['D']), P=k)
        xy = cv2.perspectiveTransform(xy, np.float64(geometry['matrix']))
    points = []
    first = 0
    step = max(1, math.ceil(len(rows) / 600))
    for i, (at, x, y) in enumerate(rows):
        if i and at - rows[i-1][0] > .2:
            first = i
        if i % step and i != len(rows)-1 and first != i:
            continue
        speed = None
        origin = max(first, i - 4)
        if calibrated and origin < i:
            metres = math.dist(xy[i, 0], xy[origin, 0]) / geometry['ppm']
            speed = round(3.6 * metres / (at - rows[origin][0]), 3)
        points.append([round(at-start, 4), speed, *xy[i, 0].round(2).tolist(), first == i])
    return dict(points=points, view=geometry and geometry['id'],
                width=geometry['width'] if geometry else 1280,
                height=geometry['height'] if geometry else 720,
                area=geometry['area'] if geometry else [], finish=geometry['finish'] if geometry else [])
