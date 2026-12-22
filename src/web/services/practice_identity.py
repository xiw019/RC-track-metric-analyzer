"""Durable car numbers, owner identities and observation track boundaries."""

import json
import re
import secrets

from .activity_catalogue import Conflict, NotFound
from .vehicle_shells import current_filter


# These aliases are shared by history, car photos, labels and live recall.
# Keep visibility inside the caller's transaction and ahead of any ranking limit.
VISIBLE_STINTS = """stints s JOIN practice_runs r ON r.id=s.run
    JOIN activities a ON a.id=r.session
    AND EXISTS (SELECT 1 FROM json_each(a.body, '$.runs') j WHERE json_extract(j.value, '$.id')=r.id)"""


def visible_stint(db, session, stint):
    row = db.execute(f"""SELECT s.* FROM {VISIBLE_STINTS}
        WHERE s.id=? AND r.session=?""", (stint, session)).fetchone()
    if not row:
        raise NotFound('Stint not found.')
    return row


def recall_profiles(db, session):
    # A corrected number cannot inherit the previous car's visual evidence.
    # Explicit confirmation may clear a review flag. Undo must restore it.
    has_review = any(r[1] == 'after_review' for r in db.execute('PRAGMA table_info(assignments)'))
    reviewed = ('(SELECT after_review FROM assignments WHERE stint=s.id ORDER BY rowid DESC LIMIT 1)'
                if has_review else 'NULL')
    return [(r['vehicle'], json.loads(r['profile'])) for r in db.execute(f"""
        SELECT s.vehicle, s.profile FROM {VISIBLE_STINTS}
        JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
        WHERE r.session=? AND s.reason IS NOT NULL AND s.profile!='null'
        {current_filter(db)}
        AND s.vehicle=COALESCE((SELECT previous FROM assignments WHERE stint=s.id ORDER BY rowid LIMIT 1),
                               s.vehicle)
        AND NOT COALESCE({reviewed}, EXISTS (SELECT 1 FROM practice_tracks WHERE stint=s.id AND method='review'))
        ORDER BY s.rowid DESC LIMIT 100""", (session,))]


def _install_photos(db):
    db.execute("""CREATE TABLE IF NOT EXISTS practice_photos (
        stint TEXT PRIMARY KEY REFERENCES stints(id), jpeg BLOB NOT NULL)""")


def photo_camera(value):
    """Never put device names, addresses or paths in photo metadata."""
    if isinstance(value, str) and re.fullmatch(r'stream|[a-f0-9]{64}', value):
        return value
    return None


def _install_photo_sources(db):
    db.execute("""CREATE TABLE IF NOT EXISTS practice_photo_sources (
        stint TEXT PRIMARY KEY REFERENCES practice_photos(stint) ON DELETE CASCADE,
        at REAL NOT NULL, track TEXT NOT NULL REFERENCES practice_tracks(id),
        camera TEXT, descriptor_version TEXT NOT NULL)""")
    # Older writers replace the JPEG without metadata. SQLite REPLACE does not
    # reliably fire DELETE triggers, so invalidate on INSERT as well.
    for event, keys in (('INSERT', 'NEW.stint'), ('UPDATE', 'OLD.stint, NEW.stint'), ('DELETE', 'OLD.stint')):
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS clear_photo_source_{event}
            AFTER {event} ON practice_photos BEGIN
                DELETE FROM practice_photo_sources WHERE stint IN ({keys});
            END""")


def install(db):
    """Backfill existing Stints once without rewriting their measurements."""
    db.execute("""CREATE TABLE IF NOT EXISTS practice_vehicles (
        id TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("""CREATE TABLE IF NOT EXISTS practice_entries (
        id TEXT PRIMARY KEY, session TEXT NOT NULL, number INTEGER NOT NULL,
        vehicle_id TEXT NOT NULL REFERENCES practice_vehicles(id),
        UNIQUE(session, number), UNIQUE(session, vehicle_id))""")
    db.execute("""CREATE TABLE IF NOT EXISTS practice_tracks (
        id TEXT PRIMARY KEY, stint TEXT NOT NULL REFERENCES stints(id),
        started REAL NOT NULL, method TEXT NOT NULL, profile TEXT NOT NULL,
        UNIQUE(stint, started))""")
    _install_photos(db)
    _install_photo_sources(db)
    db.execute("CREATE INDEX IF NOT EXISTS assignment_stint ON assignments(stint)")
    db.execute("""CREATE INDEX IF NOT EXISTS stint_vehicle ON stints(run, vehicle, started)""")
    for session, number in db.execute("""SELECT DISTINCT r.session, s.vehicle FROM stints s
            JOIN practice_runs r ON r.id=s.run LEFT JOIN practice_entries e
            ON e.session=r.session AND e.number=s.vehicle WHERE e.id IS NULL""").fetchall():
        add_entry(db, session, number)
    db.execute("""INSERT INTO practice_tracks(id, stint, started, method, profile)
        SELECT lower(hex(randomblob(12))), id, started, 'legacy', profile FROM stints s
        WHERE NOT EXISTS (SELECT 1 FROM practice_tracks WHERE stint=s.id)""")


def add_entry(db, session, number):
    vehicle = secrets.token_hex(12)
    db.execute('INSERT INTO practice_vehicles(id) VALUES(?)', (vehicle,))
    db.execute('INSERT INTO practice_entries VALUES(?,?,?,?)', (secrets.token_hex(12), session, number, vehicle))


def add_track(db, stint, at, method, profile):
    db.execute('INSERT INTO practice_tracks VALUES(?,?,?,?,?)',
               (secrets.token_hex(12), stint, at, method, json.dumps(profile, allow_nan=False)))


def prepare_changes(db):
    """Upgrade older catalogues once per editing transaction, including batch moves."""
    _install_photos(db)
    columns = {row[1] for row in db.execute('PRAGMA table_info(assignments)')}
    for column in ('before_review', 'after_review', 'before_example'):
        if column not in columns:
            db.execute(f'ALTER TABLE assignments ADD COLUMN {column} INTEGER')
    db.execute('CREATE TABLE IF NOT EXISTS practice_feedback (stint TEXT PRIMARY KEY REFERENCES stints(id))')


def record_change(db, stint, previous, vehicle, *, learn, undo):
    """Append an audit record and restore prior review and feedback on explicit undo."""
    last = db.execute("""SELECT previous, before_review, after_review, before_example
                         FROM assignments WHERE stint=? ORDER BY rowid DESC LIMIT 1""", (stint,)).fetchone()
    review = bool(last['after_review']) if last else bool(db.execute(
        "SELECT 1 FROM practice_tracks WHERE stint=? AND method='review'", (stint,)).fetchone())
    example = db.execute('SELECT rowid FROM practice_feedback WHERE stint=?', (stint,)).fetchone()
    rank = example[0] if example else None
    if undo:
        if not last or last['previous'] != vehicle or last['before_review'] is None:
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
            record['review'] = bool(change['after_review']) if 'after_review' in change.keys() else False
        for stint, number, at, duration in cursor.execute(f"""
                SELECT stint, number, at, duration FROM passages
                WHERE stint IN ({slots}) ORDER BY stint, number""", batch):
            records[stint]['laps'].append(dict(number=number, at=at, duration=duration))
    return list(records.values())
