"""Persist active Sessions, ordered Runs and source links in the caller's transaction."""

from collections import defaultdict
from datetime import date

from ...domain.activity import ActivitySession, Run, SourceLink


def install_result_choices(db):
    # Like the live journal, a choice survives Trash but is accessible only via a visible Run.
    db.execute('''CREATE TABLE run_result_choices (
        session TEXT NOT NULL, run TEXT NOT NULL, source TEXT NOT NULL,
        revision TEXT NOT NULL, generation INTEGER NOT NULL, PRIMARY KEY(session, run))''')


def install(db):
    # executescript would commit the caller's transaction before creating the tables.
    db.execute('CREATE TABLE events (id TEXT NOT NULL PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL)')
    db.execute('''CREATE TABLE activities (
        id TEXT NOT NULL PRIMARY KEY, name TEXT NOT NULL, date TEXT NOT NULL, kind TEXT NOT NULL,
        event_id TEXT REFERENCES events(id), track_name TEXT NOT NULL, notes TEXT NOT NULL,
        track_revision_id TEXT, version INTEGER NOT NULL)''')
    db.execute('''CREATE TABLE runs (
        id TEXT NOT NULL PRIMARY KEY, session TEXT NOT NULL REFERENCES activities(id) ON DELETE CASCADE,
        position INTEGER NOT NULL, name TEXT NOT NULL, notes TEXT NOT NULL)''')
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
    db.execute('''CREATE TABLE activity_trash (
        id TEXT PRIMARY KEY, body TEXT NOT NULL, version INTEGER NOT NULL,
        position INTEGER, bindings TEXT NOT NULL, removed TEXT DEFAULT CURRENT_TIMESTAMP)''')


def summaries(db):
    """Keep the home rail ordered without expanding any Runs or sources."""
    if db is None:
        return {}
    rows = db.execute('''SELECT a.id, a.name, a.date, a.kind, a.event_id, a.track_name, a.notes,
        a.track_revision_id, a.version, (SELECT count(*) FROM runs WHERE session=a.id) AS run_count
        FROM activities a ORDER BY a.rowid DESC''')
    return {row['id']: dict(row) for row in rows}


def sessions(db, key=None):
    """Load a library or one Session with a bounded number of reads."""
    if db is None:
        return []
    if key is None:
        activities = db.execute('SELECT * FROM activities ORDER BY rowid DESC')
        runs = db.execute('SELECT * FROM runs ORDER BY session, position')
        links = db.execute('SELECT * FROM run_sources ORDER BY run, position')
    else:
        activities = db.execute('SELECT * FROM activities WHERE id=?', (key,))
        runs = db.execute('SELECT * FROM runs WHERE session=? ORDER BY position', (key,))
        links = db.execute('''SELECT * FROM run_sources WHERE run IN
            (SELECT id FROM runs WHERE session=?) ORDER BY run, position''', (key,))
    sources = defaultdict(list)
    for row in links:
        sources[row['run']].append(SourceLink(row['id'], row['asset_id'], row['kind'],
                                              row['start_frame'], row['end_frame'], row['offset_s']))
    ordered = defaultdict(list)
    for row in runs:
        ordered[row['session']].append(Run(row['id'], row['name'], row['notes'], tuple(sources[row['id']])))
    return [(ActivitySession(row['id'], row['name'], date.fromisoformat(row['date']), row['kind'],
                             row['event_id'], row['track_name'], row['notes'], tuple(ordered[row['id']]),
                             row['track_revision_id']), row['version']) for row in activities]


def _metadata(session):
    return (session.name, session.date.isoformat(), session.kind, session.event_id,
            session.track_name, session.notes, session.track_revision_id, session.id)


def insert_session(db, session, version):
    db.execute('''INSERT INTO activities
        (name, date, kind, event_id, track_name, notes, track_revision_id, id, version)
        VALUES (?,?,?,?,?,?,?,?,?)''', (*_metadata(session), version))
    sync_runs(db, session)


def update_session(db, session, version):
    return db.execute('''UPDATE activities SET name=?, date=?, kind=?, event_id=?, track_name=?,
        notes=?, track_revision_id=?, version=version+1 WHERE id=? AND version=?''',
                      (*_metadata(session), version)).rowcount


def _sync_links(db, run, previous):
    old = {link.id: (i, link) for i, link in enumerate(previous)}
    for position, link in enumerate(run.sources):
        before = old.pop(link.id, None)
        if before == (position, link):
            continue
        values = (position, link.asset_id, link.kind, link.start_frame, link.end_frame,
                  link.offset_s, link.id, run.id)
        if before is None:
            db.execute('''INSERT INTO run_sources
                (position,asset_id,kind,start_frame,end_frame,offset_s,id,run) VALUES (?,?,?,?,?,?,?,?)''', values)
        else:
            db.execute('''UPDATE run_sources SET position=?,asset_id=?,kind=?,start_frame=?,end_frame=?,
                offset_s=? WHERE id=? AND run=?''', values)
    db.executemany('DELETE FROM run_sources WHERE id=? AND run=?', ((key, run.id) for key in old))


def insert_run(db, session_id, position, run):
    db.execute('INSERT INTO runs (id,session,position,name,notes) VALUES (?,?,?,?,?)',
               (run.id, session_id, position, run.name, run.notes))
    if run.sources:
        _sync_links(db, run, ())


def sync_runs(db, session, previous=()):
    """A rename or reorder must never remove and recreate existing links or their file stamps."""
    old = {run.id: (i, run) for i, run in enumerate(previous)}
    for position, run in enumerate(session.runs):
        before = old.pop(run.id, None)
        if before is None:
            insert_run(db, session.id, position, run)
            continue
        index, prior = before
        if (position, run.name, run.notes) != (index, prior.name, prior.notes):
            db.execute('UPDATE runs SET position=?,name=?,notes=? WHERE id=? AND session=?',
                       (position, run.name, run.notes, run.id, session.id))
        if run.sources != prior.sources:
            _sync_links(db, run, prior.sources)
    db.executemany('DELETE FROM runs WHERE id=? AND session=?', ((key, session.id) for key in old))
