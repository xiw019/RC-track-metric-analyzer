"""Persist active Sessions, ordered Runs and source links in the caller's transaction."""

from collections import defaultdict
from dataclasses import astuple, fields
from datetime import date
from itertools import count

from ...domain.activity import ActivitySession, Run, SourceLink


_LINK = tuple(field.name for field in fields(SourceLink))


def source_link(row):
    return SourceLink(*(row[name] for name in _LINK))


def summaries(db):
    """Keep the home rail ordered without expanding any Runs or sources."""
    if db is None:
        return {}
    rows = db.execute('''SELECT a.id, a.name, a.date, a.kind, a.event_id, a.track_name, a.notes,
        a.track_revision_id, a.version, (SELECT count(*) FROM visible_runs WHERE session=a.id) AS run_count
        FROM visible_activities a ORDER BY a.ordinal DESC''')
    return {row['id']: dict(row) for row in rows}


def sessions(db, key=None):
    """Load a library or one Session with a bounded number of reads."""
    if db is None:
        return []
    if key is None:
        activities = db.execute('SELECT * FROM visible_activities ORDER BY ordinal DESC')
        runs = db.execute('SELECT * FROM visible_runs ORDER BY session, position')
        links = db.execute('SELECT * FROM visible_sources ORDER BY run, position')
    else:
        activities = db.execute('SELECT * FROM visible_activities WHERE id=?', (key,))
        runs = db.execute('SELECT * FROM visible_runs WHERE session=? ORDER BY position', (key,))
        links = db.execute('SELECT * FROM visible_sources WHERE session=? ORDER BY run, position', (key,))
    sources = defaultdict(list)
    for row in links:
        sources[row['run']].append(source_link(row))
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
        notes=?, track_revision_id=?, version=version+1 WHERE id=? AND version=?
        AND EXISTS (SELECT 1 FROM visible_activities WHERE id=activities.id)''',
                      (*_metadata(session), version)).rowcount


def _add_links(db, run, previous):
    """Append new recordings. A saved link never changes, so its analysis stays valid."""
    if run.sources[:len(previous)] != previous:
        raise ValueError('Saving a Run cannot detach its recordings.')
    db.executemany(f"INSERT INTO run_sources ({','.join(_LINK)},run,position) VALUES ({','.join('?' * len(_LINK))},?,?)",
                   [(*astuple(link), run.id, position)
                    for position, link in enumerate(run.sources) if position >= len(previous)])


def insert_run(db, session_id, position, run):
    db.execute('INSERT INTO runs (id,session,position,name,notes) VALUES (?,?,?,?,?)',
               (run.id, session_id, position, run.name, run.notes))
    _add_links(db, run, ())


def sync_runs(db, session, previous=()):
    """A rename or reorder must never remove and recreate existing links or their file stamps."""
    # Archived Runs keep their slots even if several are restored out of order.
    reserved = {row[0] for row in db.execute('''SELECT r.position FROM activity_trash t
        JOIN runs r ON r.id=t.run WHERE t.session=?''', (session.id,))}
    slots = (i for i in count() if i not in reserved)
    old = {run.id: (i, run) for i, run in enumerate(previous)}
    for visible_index, run in enumerate(session.runs):
        position = next(slots)
        before = old.pop(run.id, None)
        if before is None:
            insert_run(db, session.id, position, run)
            continue
        index, prior = before
        if (visible_index, run.name, run.notes) != (index, prior.name, prior.notes):
            db.execute('UPDATE runs SET position=?,name=?,notes=? WHERE id=? AND session=?',
                       (position, run.name, run.notes, run.id, session.id))
        _add_links(db, run, prior.sources)
    if old:
        raise ValueError('Move Runs to Trash before removing them from a Session.')
