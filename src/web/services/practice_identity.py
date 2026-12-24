"""Durable car numbers, owner identities and observation track boundaries."""

import json
import re
import secrets

from .activity_catalogue import VISIBLE_RUNS, Conflict, NotFound
from .vehicle_shells import CURRENT_SHELL


# These aliases are shared by history, car photos, labels and live recall.
# Keep visibility inside the caller's transaction and ahead of any ranking limit.
VISIBLE_STINTS = f"{VISIBLE_RUNS} JOIN stints s ON s.run=r.id"


def visible_stint(db, session, stint):
    row = db.execute(f"""SELECT s.* FROM {VISIBLE_STINTS}
        WHERE s.id=? AND r.session=?""", (stint, session)).fetchone()
    if not row:
        raise NotFound('Stint not found.')
    return row


def recall_profiles(db, session):
    # A corrected number cannot inherit the previous car's visual evidence.
    # Explicit confirmation may clear a review flag. Undo must restore it.
    return [(r['vehicle'], json.loads(r['profile'])) for r in db.execute(f"""
        SELECT s.vehicle, s.profile FROM {VISIBLE_STINTS}
        JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
        WHERE r.session=? AND s.reason IS NOT NULL AND s.profile!='null'
        {CURRENT_SHELL}
        AND s.vehicle=COALESCE((SELECT previous FROM assignments WHERE stint=s.id ORDER BY rowid LIMIT 1),
                               s.vehicle)
        AND NOT COALESCE((SELECT after_review FROM assignments WHERE stint=s.id ORDER BY rowid DESC LIMIT 1),
                         EXISTS (SELECT 1 FROM practice_tracks WHERE stint=s.id AND method='review'))
        ORDER BY s.rowid DESC LIMIT 100""", (session,))]


def photo_camera(value):
    """Never put device names, addresses or paths in photo metadata."""
    if isinstance(value, str) and re.fullmatch(r'stream|[a-f0-9]{64}', value):
        return value
    return None


def add_track(db, stint, at, method, profile):
    db.execute('INSERT INTO practice_tracks VALUES(?,?,?,?,?)',
               (secrets.token_hex(12), stint, at, method, json.dumps(profile, allow_nan=False)))


def record_change(db, stint, previous, vehicle, *, learn, undo):
    """Append an audit record and restore prior review and feedback on explicit undo."""
    last = db.execute("""SELECT previous, before_review, after_review, before_example
                         FROM assignments WHERE stint=? ORDER BY rowid DESC LIMIT 1""", (stint,)).fetchone()
    review = bool(last['after_review']) if last else bool(db.execute(
        "SELECT 1 FROM practice_tracks WHERE stint=? AND method='review'", (stint,)).fetchone())
    example = db.execute('SELECT rowid FROM practice_feedback WHERE stint=?', (stint,)).fetchone()
    rank = example[0] if example else None
    if undo:
        if not last or last['previous'] != vehicle:
            raise Conflict('Reopen the completed Stint before assigning a car.')
        after = last['before_review']
        restore = last['before_example']
    else:
        after = review if not learn and vehicle == previous else False
        restore = None
    change = db.execute("""INSERT INTO assignments
        (stint,previous,vehicle,before_review,after_review,before_example) VALUES(?,?,?,?,?,?)""",
                        (stint, previous, vehicle, review, after, rank))
    db.execute('UPDATE stints SET vehicle=? WHERE id=?', (vehicle, stint))
    db.execute('DELETE FROM practice_feedback WHERE stint=?', (stint,))
    if restore is not None or (not undo and learn):
        # Preserve the old rank on undo, but never revive feedback for a deleted photo.
        db.execute('INSERT INTO practice_feedback(rowid,stint) SELECT ?,stint FROM practice_photos WHERE stint=?',
                   (restore if undo else change.lastrowid, stint))


def describe(db, rows):
    """Load the visible Stints in admission order within the caller's snapshot."""
    records = {row['id']: dict(row, tracks=[], corrections=[], review=False, laps=[]) for row in rows}
    keys = list(records)
    cursor = db.cursor()
    cursor.row_factory = None
    # Stay below the parameter limit even on older desktop SQLite builds.
    for offset in range(0, len(keys), 500):
        batch = keys[offset:offset + 500]
        slots = ','.join('?' for _ in batch)
        for stint, key, started, method in cursor.execute(f"""
                SELECT stint, id, started, method FROM practice_tracks
                WHERE stint IN ({slots}) ORDER BY stint, started""", batch):
            record = records[stint]
            record['tracks'].append(dict(id=key, started=started, method=method))
            if method == 'review':
                record['review'] = True
        for change in db.execute(f"""
                SELECT * FROM assignments WHERE stint IN ({slots}) ORDER BY stint, rowid""", batch):
            record = records[change['stint']]
            record['corrections'].append({k: change[k] for k in ('previous', 'vehicle', 'changed')})
            record['review'] = bool(change['after_review'])
        for stint, number, at, duration in cursor.execute(f"""
                SELECT stint, number, at, duration FROM passages
                WHERE stint IN ({slots}) ORDER BY stint, number""", batch):
            records[stint]['laps'].append(dict(number=number, at=at, duration=duration))
    return list(records.values())
