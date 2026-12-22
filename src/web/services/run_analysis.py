"""Read committed timing data independently of the capture worker."""

import json
import math

import cv2
import numpy as np

from .activity_catalogue import NotFound


class RunAnalysis:
    def __init__(self, workspace, session, run):
        self.catalogue = workspace.catalogue
        self.session = session
        self.run = run

    def _check(self, db):
        if db and db.execute("SELECT 1 FROM sqlite_master WHERE name='practice_runs'").fetchone():
            row = db.execute("""SELECT a.body, r.reason FROM activities a
                JOIN practice_runs r ON r.session=a.id WHERE a.id=? AND r.id=?""",
                             (self.session, self.run)).fetchone()
            if row:
                for run in json.loads(row['body'])['runs']:
                    if run['id'] == self.run:
                        return run['name'], row['reason']
        raise NotFound('Run not found.')

    def summary(self, after=0):
        with self.catalogue.transaction() as db:
            name, reason = self._check(db)
            entries = db.execute("""SELECT s.id, s.vehicle, s.reason,
                EXISTS(SELECT 1 FROM practice_tracks WHERE stint=s.id AND method='review')
                AND NOT EXISTS(SELECT 1 FROM assignments WHERE stint=s.id) AS review
                FROM stints s WHERE s.run=? ORDER BY s.rowid""", (self.run,)).fetchall()
            laps = db.execute("""SELECT p.rowid AS cursor, p.stint, p.number, p.duration
                FROM passages p JOIN stints s ON s.id=p.stint
                WHERE s.run=? AND p.rowid>? ORDER BY p.rowid LIMIT 500""",
                              (self.run, after)).fetchall()
        return dict(name=name, reason=reason, entries=[dict(s, review=bool(s['review'])) for s in entries],
                    laps=[dict(lap) for lap in laps], more=len(laps) == 500)

    def trace(self, stint, number):
        with self.catalogue.transaction() as db:
            self._check(db)
            lap = db.execute("""SELECT p.at, p.duration FROM passages p JOIN stints s ON s.id=p.stint
                WHERE s.run=? AND s.id=? AND p.number=?""", (self.run, stint, number)).fetchone()
            if not lap:
                raise NotFound('Lap not found.')
            geometry = None
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='live_geometry'").fetchone():
                row = db.execute('SELECT projection FROM live_geometry WHERE stint=?', (stint,)).fetchone()
                if row:
                    geometry = json.loads(row[0])
            start = lap['at'] - lap['duration']
            rows = db.execute("""SELECT at, x+width/2, y+height/2 FROM positions
                WHERE stint=? AND at BETWEEN ? AND ? ORDER BY at LIMIT 36001""",
                              (stint, start, lap['at'])).fetchall()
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
