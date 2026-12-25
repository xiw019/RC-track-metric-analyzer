"""Install the entire Run library in its first writer transaction."""


def install(db):
    # executescript would commit the caller's transaction before creating the tables.
    db.execute('CREATE TABLE events (id TEXT NOT NULL PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL)')
    db.execute('''CREATE TABLE activities (
        id TEXT NOT NULL PRIMARY KEY, name TEXT NOT NULL, date TEXT NOT NULL, kind TEXT NOT NULL,
        event_id TEXT REFERENCES events(id), track_name TEXT NOT NULL, notes TEXT NOT NULL,
        track_revision_id TEXT, version INTEGER NOT NULL)''')
    db.execute('''CREATE TABLE runs (
        id TEXT NOT NULL PRIMARY KEY, session TEXT NOT NULL REFERENCES activities(id) ON DELETE CASCADE,
        position INTEGER NOT NULL, name TEXT NOT NULL, notes TEXT NOT NULL, UNIQUE(session, id))''')
    db.execute('CREATE INDEX session_runs ON runs(session, position)')
    db.execute('''CREATE TABLE run_sources (
        id TEXT NOT NULL PRIMARY KEY, run TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        position INTEGER NOT NULL, asset_id TEXT NOT NULL, kind TEXT NOT NULL,
        start_frame INTEGER, end_frame INTEGER, offset_s REAL)''')
    db.execute('CREATE INDEX ordered_sources ON run_sources(run, position)')
    db.execute('''CREATE TABLE recording_views (
        id TEXT NOT NULL PRIMARY KEY REFERENCES run_sources(id) ON DELETE CASCADE,
        asset_id TEXT NOT NULL, name TEXT NOT NULL, size INTEGER NOT NULL,
        modified INTEGER NOT NULL, first INTEGER NOT NULL, last INTEGER NOT NULL)''')
    # Editable inputs of one source. Every write bumps revision in its own transaction.
    db.execute('''CREATE TABLE setup (
        source TEXT NOT NULL PRIMARY KEY REFERENCES recording_views(id) ON DELETE CASCADE,
        revision INTEGER NOT NULL, calibration TEXT, timing TEXT, lens TEXT)''')
    # One row per tracking publication. Its samples live in the immutable file
    # studio/{source}/tracks-{id}.json. Inserting the row is the commit, and a
    # rerun replaces the row for its source in the same transaction.
    db.execute('''CREATE TABLE analysis (
        id TEXT NOT NULL PRIMARY KEY,
        source TEXT NOT NULL UNIQUE REFERENCES recording_views(id) ON DELETE CASCADE,
        fps REAL NOT NULL, laps_setup INTEGER, edits INTEGER NOT NULL DEFAULT 0,
        created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, length REAL, finish TEXT)''')
    # Rows keep the order of the samples file. first and last bound the observed
    # frames. alias is a display override. summary is the JSON of metrics.car_summary,
    # written with the laps. length on the analysis is the lap length in metres that
    # the sectors divide, when laps could be aligned by distance. finish on the analysis
    # is the JSON of the line the system chose because the setup had none, else NULL.
    db.execute('''CREATE TABLE analysis_track (
        analysis TEXT NOT NULL REFERENCES analysis(id) ON DELETE CASCADE, track INTEGER NOT NULL,
        name TEXT, alias TEXT, first INTEGER, last INTEGER, summary TEXT,
        PRIMARY KEY(analysis, track))''')
    # Seconds on the source clock, measured with setup revision analysis.laps_setup.
    # A lap ends at its crossing, like a Live passage. missed counts frames without
    # an observation. sectors is a JSON list of three durations or NULL.
    db.execute('''CREATE TABLE lap (
        analysis TEXT NOT NULL, track INTEGER NOT NULL, number INTEGER NOT NULL,
        at REAL NOT NULL, duration REAL NOT NULL, started REAL NOT NULL, estimated INTEGER NOT NULL,
        missed INTEGER NOT NULL, sectors TEXT,
        PRIMARY KEY(analysis, track, number),
        FOREIGN KEY(analysis, track) REFERENCES analysis_track(analysis, track) ON DELETE CASCADE) WITHOUT ROWID''')
    db.execute('''CREATE TABLE activity_trash (
        id TEXT NOT NULL PRIMARY KEY, session TEXT NOT NULL REFERENCES activities(id),
        run TEXT UNIQUE, removed TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(session, run) REFERENCES runs(session, id))''')
    db.execute('CREATE UNIQUE INDEX hidden_sessions ON activity_trash(session) WHERE run IS NULL')
    # A Session marker hides its entire tree. A Run marker remains independent
    # so restoring its parent cannot also restore a previously hidden Run.
    db.execute('''CREATE VIEW visible_activities AS
        SELECT a.rowid AS ordinal, a.* FROM activities a WHERE NOT EXISTS
        (SELECT 1 FROM activity_trash t WHERE t.session=a.id AND t.run IS NULL)''')
    db.execute('''CREATE VIEW visible_runs AS
        SELECT r.* FROM runs r JOIN visible_activities a ON a.id=r.session
        WHERE NOT EXISTS (SELECT 1 FROM activity_trash t WHERE t.run=r.id)''')
    db.execute('''CREATE VIEW visible_sources AS
        SELECT s.*, r.session FROM run_sources s JOIN visible_runs r ON r.id=s.run''')
    # Like the live journal, a choice survives Trash but is accessible only via a visible Run.
    db.execute('''CREATE TABLE run_result_choices (
        session TEXT NOT NULL, run TEXT NOT NULL, source TEXT NOT NULL,
        revision TEXT NOT NULL, generation INTEGER NOT NULL, PRIMARY KEY(session, run),
        FOREIGN KEY(session, run) REFERENCES runs(session, id))''')
    _tracks(db)
    _vehicles(db)
    _journal(db)
    _assignments(db)
    # tracks is the published generation the job started from.
    db.execute("""CREATE TABLE tracking_receipts (
        id TEXT PRIMARY KEY, source TEXT NOT NULL, binding TEXT NOT NULL,
        tracks TEXT NOT NULL, snapshot TEXT NOT NULL)""")


def _tracks(db):
    db.execute('CREATE TABLE tracks (id TEXT PRIMARY KEY, name TEXT NOT NULL)')
    db.execute('''CREATE TABLE layouts (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, track TEXT NOT NULL REFERENCES tracks(id))''')
    db.execute('''CREATE TABLE revisions (
        id TEXT PRIMARY KEY, layout TEXT NOT NULL REFERENCES layouts(id),
        number INTEGER NOT NULL, body TEXT NOT NULL, UNIQUE(layout, number))''')
    # The newest row of a revision and video is its current alignment.
    db.execute('''CREATE TABLE registrations (
        id TEXT PRIMARY KEY, revision TEXT NOT NULL REFERENCES revisions(id),
        video TEXT NOT NULL, body TEXT NOT NULL)''')
    db.execute('CREATE INDEX registration_history ON registrations(revision, video)')
    # Recognition features of a published revision, or of a Session without a map.
    db.execute('CREATE TABLE floor_references (id TEXT PRIMARY KEY, body TEXT NOT NULL)')
    db.execute('''CREATE TABLE match_decisions (
        id INTEGER PRIMARY KEY, session TEXT NOT NULL, source TEXT NOT NULL, body TEXT NOT NULL)''')
    db.execute('CREATE INDEX match_history ON match_decisions(session, source)')
    db.execute('''CREATE TABLE live_finishes (
        scope TEXT NOT NULL, device TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY(scope, device))''')


def _vehicles(db):
    db.execute("""CREATE TABLE practice_vehicles (
        id TEXT PRIMARY KEY, name TEXT, shared INTEGER NOT NULL DEFAULT 1 CHECK(shared IN (0,1)))""")
    db.execute("""CREATE TABLE practice_entries (
        id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES activities(id), number INTEGER NOT NULL,
        vehicle_id TEXT NOT NULL REFERENCES practice_vehicles(id),
        UNIQUE(session, number), UNIQUE(session, vehicle_id))""")


def _assignments(db):
    # car is a Stint ID, or source/analysis/track for a recording. Trash hides the Run
    # but keeps its history available for restore. label is the revision that confirmed
    # the photo for training. undo_to is the revision that Undo brings back.
    db.execute("""CREATE TABLE assignments (
        id INTEGER PRIMARY KEY, session TEXT NOT NULL, car TEXT NOT NULL, revision INTEGER NOT NULL,
        vehicle TEXT, review INTEGER NOT NULL, label INTEGER, undo_to INTEGER, UNIQUE(car, revision),
        FOREIGN KEY(session, vehicle) REFERENCES practice_entries(session, vehicle_id))""")
    db.execute("""CREATE VIEW current_assignments AS
        SELECT a.* FROM assignments a WHERE NOT EXISTS
        (SELECT 1 FROM assignments b WHERE b.car=a.car AND b.revision>a.revision)""")
    # Every car that a driver can name. first and last are on the clock of its Run source.
    db.execute("""CREATE VIEW observed_cars AS
        SELECT r.session, r.id AS run, 'live' AS source, s.id AS car, s.rowid AS position,
            NULL AS name, s.started AS first, s.seen AS last, s.reason IS NULL AS open
        FROM stints s JOIN visible_runs r ON r.id=s.run
        UNION ALL
        SELECT v.session, v.run, v.id, v.id || '/' || a.id || '/' || t.track, t.rowid,
            COALESCE(NULLIF(t.alias, ''), NULLIF(t.name, ''), '#' || t.track), t.first, t.last, 0
        FROM visible_sources v JOIN analysis a ON a.source=v.id JOIN analysis_track t ON t.analysis=a.id""")


def _journal(db):
    db.execute("""CREATE TABLE practice_runs (
        id TEXT PRIMARY KEY, session TEXT NOT NULL, started REAL, marks TEXT,
        created TEXT DEFAULT CURRENT_TIMESTAMP, reason TEXT,
        FOREIGN KEY(session, id) REFERENCES runs(session, id))""")
    db.execute("""CREATE TABLE stints (
        id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES practice_runs(id), started REAL, seen REAL,
        profile TEXT, reason TEXT, summary TEXT)""")
    # One lap of a Stint. It started at at - duration and is never estimated, because
    # the Live clock does not time across a gap. The writer stores the Stint's
    # metrics.car_summary in stints.summary with each passage.
    db.execute("""CREATE TABLE passages (
        stint TEXT NOT NULL REFERENCES stints(id), number INTEGER, at REAL, duration REAL, PRIMARY KEY(stint, number))""")
    db.execute("""CREATE TABLE positions (
        stint TEXT, at REAL, x REAL, y REAL, width REAL, height REAL,
        PRIMARY KEY(stint, at)) WITHOUT ROWID""")
    db.execute("""CREATE TABLE practice_clips (
        name TEXT PRIMARY KEY, session TEXT, run TEXT, started REAL,
        created TEXT DEFAULT CURRENT_TIMESTAMP, state TEXT)""")
    db.execute("CREATE INDEX run_session ON practice_runs(session)")
    db.execute("CREATE INDEX stint_run ON stints(run)")
    db.execute("""CREATE TABLE live_geometry (
        stint TEXT PRIMARY KEY REFERENCES stints(id), projection TEXT NOT NULL)""")
    db.execute("""CREATE TABLE practice_tracks (
        id TEXT PRIMARY KEY, stint TEXT NOT NULL REFERENCES stints(id),
        started REAL NOT NULL, method TEXT NOT NULL, profile TEXT NOT NULL,
        UNIQUE(stint, started))""")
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
    db.execute("""CREATE TABLE vehicle_shells (
        event INTEGER PRIMARY KEY AUTOINCREMENT,
        vehicle_id TEXT NOT NULL REFERENCES practice_vehicles(id), revision INTEGER NOT NULL,
        UNIQUE(vehicle_id, revision))""")
    db.execute("""CREATE TABLE stint_shells (
        stint TEXT PRIMARY KEY REFERENCES stints(id), event INTEGER NOT NULL REFERENCES vehicle_shells(event))""")
    db.execute("""CREATE TRIGGER capture_shell_event AFTER INSERT ON stints BEGIN
        INSERT INTO stint_shells(stint, event) SELECT NEW.id, event FROM vehicle_shells ORDER BY event DESC LIMIT 1;
    END""")
    db.execute("""CREATE TABLE practice_photo_archive (
        id INTEGER PRIMARY KEY CHECK(id=1), photo_limit INTEGER, revision INTEGER NOT NULL)""")
