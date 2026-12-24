"""Durable car numbers, owner identities and observation track boundaries."""

import json
import re
import secrets

from .activity_catalogue import VISIBLE_RUNS, Conflict, NotFound
from .vehicle_directory import install as install_directory
from .vehicle_shells import capture_shells, current_filter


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
        {current_filter(db)}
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


def install(db):
    """Create the Live identity journal in the first timing transaction."""
    install_directory(db)
    capture_shells(db)
    db.execute("""CREATE TABLE assignments (
        stint TEXT NOT NULL REFERENCES stints(id), previous INTEGER NOT NULL, vehicle INTEGER NOT NULL,
        changed TEXT DEFAULT CURRENT_TIMESTAMP, before_review INTEGER NOT NULL, after_review INTEGER NOT NULL,
        before_example INTEGER)""")
    db.execute("CREATE INDEX assignment_stint ON assignments(stint)")
    db.execute("CREATE INDEX stint_vehicle ON stints(run, vehicle, started)")
    db.execute("""CREATE TABLE practice_tracks (
        id TEXT PRIMARY KEY, stint TEXT NOT NULL REFERENCES stints(id),
        started REAL NOT NULL, method TEXT NOT NULL, profile TEXT NOT NULL,
        UNIQUE(stint, started))""")
    db.execute("""CREATE TABLE practice_feedback (stint TEXT PRIMARY KEY REFERENCES stints(id))""")
    db.execute("""CREATE TABLE practice_photos (
        stint TEXT PRIMARY KEY REFERENCES stints(id), jpeg BLOB NOT NULL)""")
    db.execute("CREATE TABLE practice_deleted_photos (stint TEXT PRIMARY KEY REFERENCES stints(id))")
    db.execute("""CREATE TABLE practice_photo_sources (
        stint TEXT PRIMARY KEY REFERENCES practice_photos(stint) ON DELETE CASCADE,
        at REAL NOT NULL, track TEXT NOT NULL REFERENCES practice_tracks(id),
        camera TEXT, descriptor_version TEXT NOT NULL)""")
    # Replacing a JPEG can skip DELETE triggers. Invalidate its metadata on INSERT too.
    for event, keys in (('INSERT', 'NEW.stint'), ('UPDATE', 'OLD.stint, NEW.stint'), ('DELETE', 'OLD.stint')):
        db.execute(f"""CREATE TRIGGER clear_photo_source_{event}
            AFTER {event} ON practice_photos BEGIN
                DELETE FROM practice_photo_sources WHERE stint IN ({keys});
            END""")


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
