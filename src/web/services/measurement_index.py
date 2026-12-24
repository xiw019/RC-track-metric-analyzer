"""Small, replaceable timing projections keyed by the original recording generation."""

import json


def stamp(path):
    info = path.stat()
    # This is a lookup hint. Reading a report and accepting a write still
    # validate the full content digest, including edits preserving the stamp.
    return f'{info.st_ino}/{info.st_size}/{info.st_mtime_ns}'


def stage(db, source, path, analysis):
    # The candidate is not yet committed. Preserve the current timing index
    # if the worker exits before the atomic rename.
    db.execute('DELETE FROM measurements WHERE source=? AND setup IS NULL', (source,))
    db.execute('''INSERT OR REPLACE INTO measurements(source, stamp, analysis)
                  VALUES(?,?,?)''', (source, stamp(path), analysis))


def lookup(db, source):
    try:
        token = stamp(source.tracks_path)
    except FileNotFoundError:
        return None
    return db.execute('SELECT analysis, setup FROM measurements WHERE source=? AND stamp=?',
                      (source.video_id, token)).fetchone()


def publish(db, source, versions, result):
    """Persist lap facts without copying telemetry, projected paths or vehicle assignments."""
    cars = [dict(track=car['id'], name=car.get('name') or f"#{car['id']}",
                 laps=[dict(number=lap['lap_number'], duration=lap['lap_time'],
                            estimated=bool(lap.get('estimated'))) for lap in car['laps']])
            for car in result['cars']]
    db.execute('DELETE FROM measurements WHERE source=?', (source.video_id,))
    db.execute('''INSERT INTO measurements VALUES(?,?,?,?,?)''',
               (source.video_id, stamp(source.tracks_path), versions.tracks.partition(':')[0],
                versions.setup, json.dumps(cars, allow_nan=False)))


def read(db, source, revision):
    tracks, setup = revision.split('.')
    analysis = tracks.partition(':')[0]
    row = db.execute('SELECT laps FROM measurements WHERE source=? AND analysis=? AND setup=?',
                     (source.video_id, analysis, setup)).fetchone()
    if not row:
        return None
    cars = json.loads(row[0])
    if ':' in tracks:
        names = json.loads(source.names_path(analysis).read_bytes())
        for car in cars:
            car['name'] = names.get(str(car['track']), car['name'])
    return cars
