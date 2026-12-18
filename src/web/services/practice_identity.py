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


def describe(db, row):
    tracks = [dict(track) for track in db.execute("""SELECT id, started, method FROM practice_tracks
        WHERE stint=? ORDER BY started""", (row['id'],))]
    corrections = [dict(item) for item in db.execute("""SELECT previous, vehicle, changed
        FROM assignments WHERE stint=? ORDER BY rowid""", (row['id'],))]
    return dict(row, tracks=tracks, corrections=corrections,
                review=any(t['method'] == 'review' for t in tracks) and not corrections,
                laps=[dict(lap) for lap in db.execute(
                    'SELECT number,at,duration FROM passages WHERE stint=? ORDER BY number', (row['id'],))])
