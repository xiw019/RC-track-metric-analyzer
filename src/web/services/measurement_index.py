"""Small, replaceable timing projections keyed by the original recording generation."""

import hashlib
import json


def stamp(path):
    info = path.stat()
    # This is a lookup hint. Reading a report and accepting a write still
    # validate the full content digest, including edits preserving the stamp.
    return f'{info.st_ino}/{info.st_size}/{info.st_mtime_ns}'


def _checksum(source, token, analysis, setup, facts):
    # Bind the compact projection to its link and generation as well as its contents.
    digest = hashlib.sha256(json.dumps([source, token, analysis, setup]).encode())
    if facts:
        digest.update(facts)
    return digest.digest()


def _store(db, source, token, analysis, setup=None, facts=None):
    checksum = _checksum(source, token, analysis, setup, facts)
    db.execute('INSERT OR REPLACE INTO measurements VALUES(?,?,?,?,?,?)',
               (source, token, analysis, setup, facts, checksum))


def stage(db, source, path, analysis):
    # The candidate is not yet committed. Preserve the current timing index
    # if the worker exits before the atomic rename.
    db.execute('DELETE FROM measurements WHERE source=? AND setup IS NULL', (source,))
    _store(db, source, stamp(path), analysis)


def lookup_many(db, sources):
    """Resolve only current file generations, including an unpublished staged generation."""
    stamps = {}
    for source in sources:
        try:
            stamps[source.video_id] = stamp(source.tracks_path)
        except FileNotFoundError:
            continue
    if not stamps:
        return {}
    rows = db.execute("""SELECT source, stamp, analysis, setup, CAST(laps AS BLOB) AS laps, CAST(checksum AS BLOB) AS checksum
        FROM json_each(?) j CROSS JOIN measurements m ON m.source=j.key AND m.stamp=j.value
        WHERE typeof(analysis)='text' AND analysis NOT GLOB '*[^0-9a-f]*'
          AND (setup IS NULL OR (typeof(setup)='text' AND setup NOT GLOB '*[^0-9a-f]*'))""",
                      (json.dumps(stamps),))
    return {row['source']: row for row in rows if _checksum(*row[:5]) == row['checksum']}


def lookup(db, source):
    return lookup_many(db, [source]).get(source.video_id)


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
    _store(db, source.video_id, stamp(source.tracks_path), versions.tracks.partition(':')[0],
           versions.setup, facts.encode())


def read(row, source, tracks, setup):
    if not matches(row, tracks, setup):
        return None
    summary = json.loads(row['laps'])
    aliases = source.aliases(tracks)
    summary['damaged_names'] = aliases is None
    if aliases:
        for car in summary['cars']:
            car['name'] = aliases.get(str(car['track']), car['name'])
    return summary
