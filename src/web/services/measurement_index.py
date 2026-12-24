"""Small, replaceable timing projections keyed by the original recording generation."""

import hashlib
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


def verified(row):
    # Staged generations have no timing facts yet. A damaged publication is
    # a cache miss, even when the stored JSON still parses.
    if row is None or row['setup'] is None:
        return row
    facts = row['laps']
    if facts and hashlib.sha256(facts).digest() == row['checksum']:
        return row
    return None


def lookup(db, source):
    try:
        token = stamp(source.tracks_path)
    except FileNotFoundError:
        return None
    row = db.execute('''SELECT analysis, setup, CAST(laps AS BLOB) AS laps, checksum
                        FROM measurements WHERE source=? AND stamp=?''', (source.video_id, token)).fetchone()
    return verified(row)


def matches(indexed, tracks, setup):
    return bool(indexed and indexed['analysis'] == tracks.partition(':')[0] and indexed['setup'] == setup)


def compact(result, originals):
    """Only immutable timing facts belong here. Resolve vehicle ownership on read."""
    fps = result['video']['fps']

    def lap_fact(lap):
        return dict(number=lap['lap_number'], duration=lap['lap_time'], estimated=bool(lap.get('estimated')),
                    start=lap.get('start_time', lap['start_frame'] / fps),
                    end=lap.get('end_time', lap['end_frame'] / fps))

    cars = [dict(track=car['id'], name=originals.get(car['id']) or f"#{car['id']}",
                 laps=[lap_fact(lap) for lap in car['laps']]) for car in result['cars']]
    setup = result.get('calibration') or result.get('timing') or {}
    return json.dumps(dict(cars=cars, has_finish=bool(setup.get('finish')), fps=fps), allow_nan=False)


def publish(db, source, versions, facts):
    # An active worker may have staged the next generation before the old
    # report was reopened. Only retire the previous published projection.
    db.execute('DELETE FROM measurements WHERE source=? AND setup IS NOT NULL', (source.video_id,))
    db.execute('INSERT OR REPLACE INTO measurements VALUES(?,?,?,?,?,?)',
               (source.video_id, stamp(source.tracks_path), versions.tracks.partition(':')[0],
                versions.setup, facts, hashlib.sha256(facts.encode()).digest()))


def read(db, source, revision):
    tracks, setup = revision.split('.')
    row = lookup(db, source)
    if not matches(row, tracks, setup):
        return None
    summary = json.loads(row['laps'])
    aliases = source.aliases(tracks)
    summary['damaged_names'] = aliases is None
    if aliases:
        for car in summary['cars']:
            car['name'] = aliases.get(str(car['track']), car['name'])
    return summary
