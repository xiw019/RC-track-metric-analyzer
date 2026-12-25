"""Durable car numbers, identities and observation track boundaries."""

import json
import re
import secrets

from ...analysis.metrics import car_summary
from .activity_catalogue import VISIBLE_RUNS, Conflict, NotFound
from .vehicle_shells import CURRENT_SHELL


# These aliases are shared by history, car photos, labels and live recall.
# Keep visibility inside the caller's transaction and ahead of any ranking limit.
VISIBLE_STINTS = f"""{VISIBLE_RUNS} JOIN stints s ON s.run=r.id
    JOIN current_assignments a ON a.car=s.id"""


def visible_stint(db, session, stint):
    row = db.execute(f"""SELECT s.*, a.vehicle, a.revision FROM {VISIBLE_STINTS}
        WHERE s.id=? AND r.session=?""", (stint, session)).fetchone()
    if not row:
        raise NotFound('Stint not found.')
    return row


def recall_profiles(db, session):
    # A corrected number cannot inherit the previous car's visual evidence.
    # Explicit confirmation may clear a review flag. Undo must restore it.
    return [(number, json.loads(profile)) for number, profile in db.execute(f"""
        SELECT e.number, s.profile FROM {VISIBLE_STINTS}
        JOIN practice_entries e ON e.session=r.session AND e.vehicle_id=a.vehicle
        WHERE r.session=? AND s.reason IS NOT NULL AND s.profile!='null'
        {CURRENT_SHELL}
        AND a.vehicle=(SELECT vehicle FROM assignments WHERE car=s.id AND revision=0)
        AND NOT a.review
        ORDER BY s.rowid DESC LIMIT 100""", (session,))]


def photo_camera(value):
    """Never put device names, addresses or paths in photo metadata."""
    if isinstance(value, str) and re.fullmatch(r'stream|[a-f0-9]{64}', value):
        return value
    return None


def add_segment(db, stint, at, method):
    db.execute('INSERT INTO stint_segments VALUES(?,?,?)', (stint, at, method))


def require_session(db, session):
    if db is None or not db.execute('SELECT 1 FROM visible_activities WHERE id=?', (session,)).fetchone():
        raise NotFound('Session not found.')


def recent_laps(catalogue, session, before, limit):
    """Page committed passages, including open Stints, in one read snapshot."""
    with catalogue.transaction() as db:
        require_session(db, session)
        visible = f'SELECT r.id, u.name FROM {VISIBLE_RUNS} WHERE r.session=:session'
        if not db.execute(visible + ' LIMIT 1', dict(session=session)).fetchone():
            return dict(laps=[], more=False)
        # Keep the reverse rowid seek outermost. Starting at Stints would
        # collect and sort the entire session before returning the first page.
        rows = db.execute(f"""WITH visible AS ({visible})
            SELECT p.rowid AS cursor, s.run, visible.name AS run_name, p.stint, s.started,
                e.number AS vehicle, v.name, p.number, p.duration
            FROM passages p CROSS JOIN stints s ON s.id=p.stint
            CROSS JOIN visible ON visible.id=s.run
            CROSS JOIN current_assignments a ON a.car=s.id
            CROSS JOIN practice_entries e ON e.session=:session AND e.vehicle_id=a.vehicle
            CROSS JOIN practice_vehicles v ON v.id=a.vehicle
            WHERE p.rowid<=:last
            ORDER BY p.rowid DESC LIMIT :size""",
            dict(last=before-1 if before is not None else 2**63-1,
                 session=session, size=limit+1)).fetchall()
    return dict(laps=[dict(row) for row in rows[:limit]], more=len(rows) > limit)


def history(db, session, runs=None):
    """Load visible Stints in admission order, optionally for adopted Live clocks only."""
    require_session(db, session)
    if runs == []:
        return []
    rows = db.execute(f"""SELECT s.id, s.run, e.number AS vehicle, s.started, s.seen, s.reason, s.summary, r.created,
        e.id AS entry_id, e.vehicle_id, a.revision, a.review, a.undo_to IS NOT NULL AS can_undo
        FROM {VISIBLE_STINTS}
        JOIN practice_entries e ON e.session=r.session AND e.vehicle_id=a.vehicle
        WHERE r.session=:session AND (:runs IS NULL OR s.run IN (SELECT value FROM json_each(:runs)))
        ORDER BY s.rowid""", dict(session=session, runs=None if runs is None else json.dumps(runs)))
    records = {row['id']: dict(row, review=bool(row['review']), can_undo=bool(row['can_undo']),
                               on_track=row['reason'] is None, laps=[],
                               summary=json.loads(row['summary']) if row['summary'] else car_summary([]))
               for row in rows}
    if not records:
        return []
    keys = (json.dumps(list(records)),)
    for stint, number, at, duration, missed, sectors in db.execute("""
            SELECT stint, number, at, duration, missed, sectors FROM passages
            WHERE stint IN (SELECT value FROM json_each(?)) ORDER BY stint, number""", keys):
        records[stint]['laps'].append(dict(number=number, at=at, duration=duration, missed=missed,
                                           sectors=json.loads(sectors) if sectors else None))
    return list(records.values())
