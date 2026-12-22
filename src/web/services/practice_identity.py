"""Durable car numbers, owner identities and observation track boundaries."""

import json
import secrets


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
    db.execute("""CREATE TABLE IF NOT EXISTS practice_photos (
        stint TEXT PRIMARY KEY REFERENCES stints(id), jpeg BLOB NOT NULL)""")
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
        for stint, previous, vehicle, changed in cursor.execute(f"""
                SELECT stint, previous, vehicle, changed FROM assignments
                WHERE stint IN ({slots}) ORDER BY stint, rowid""", batch):
            record = records[stint]
            record['corrections'].append(dict(previous=previous, vehicle=vehicle, changed=changed))
            record['review'] = False
        for stint, number, at, duration in cursor.execute(f"""
                SELECT stint, number, at, duration FROM passages
                WHERE stint IN ({slots}) ORDER BY stint, number""", batch):
            records[stint]['laps'].append(dict(number=number, at=at, duration=duration))
    return list(records.values())
