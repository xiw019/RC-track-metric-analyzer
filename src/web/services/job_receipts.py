"""Durable checkpoints for jobs tied to a Run. Never replay a request on startup."""

from dataclasses import asdict
import json
import logging

from .activity_catalogue import ActivityCatalogue, CatalogueUnavailable
from .recording_store import Recording, RecordingStore, TracksChanged, current_analysis, tracks_version


def admit(recording: Recording, snapshot, tracks, limit):
    with ActivityCatalogue(recording.owner_root).transaction(write=True) as db:
        db.execute('INSERT INTO tracking_receipts VALUES(?,?,?,?,?)',
                   (snapshot['id'], recording.video_id, json.dumps(asdict(recording.source)),
                    tracks, json.dumps(snapshot)))
        db.execute('''DELETE FROM tracking_receipts WHERE rowid IN
                      (SELECT rowid FROM tracking_receipts ORDER BY rowid DESC LIMIT -1 OFFSET ?)''',
                   (limit,))


def finish(recording, snapshot):
    try:
        with ActivityCatalogue(recording.owner_root).transaction(write=True) as db:
            return db.execute('UPDATE tracking_receipts SET snapshot=? WHERE id=?',
                              (json.dumps(snapshot), snapshot['id'])).rowcount == 1
    except CatalogueUnavailable:
        logging.getLogger(__name__).warning('Tracking receipt update failed for %s', snapshot['id'], exc_info=True)
        return False


def read(store: RecordingStore, owner, *, job_id=None, recording=None, unsaved=None):
    """Resolve a job this worker is no longer running. The analysis it committed carries its id."""
    catalogue = ActivityCatalogue(store.data_root / 'users' / owner)
    with catalogue.transaction() as db:
        if db is None:
            return None
        if job_id is not None:
            row = db.execute('SELECT * FROM tracking_receipts WHERE id=?', (job_id,)).fetchone()
        else:
            row = db.execute('SELECT * FROM tracking_receipts WHERE source=? ORDER BY rowid DESC LIMIT 1',
                             (recording.video_id,)).fetchone()
        if not row:
            return None
        job = json.loads(row['snapshot'])
        source = catalogue.bound_recording(db, row['source'])
        analysis = current_analysis(db, row['source'])
    if not source or json.loads(row['binding']) != asdict(source) or (recording and recording.source != source):
        return None
    # A final write may have failed. Its public status is subject to the same
    # binding, archive and retention checks as the durable admission record.
    if unsaved and (owner, row['id']) in unsaved:
        return unsaved[owner, row['id']].copy()
    if job['status'] in ('cancelled', 'error'):
        return job
    current = tracks_version(analysis)
    if analysis and analysis.id == row['id']:
        return dict(job, status='done', message='Tracking complete', progress=1, tracks_version=current)
    if job['status'] == 'done' or current != row['tracks']:
        job.pop('tracks_version', None)
        return dict(job, status='error', conflict='tracks', message=TracksChanged().detail)
    # A queued row without its committed analysis means the worker died. The
    # previous report is still readable, but it cannot complete this job.
    return dict(job, status='error', interrupted=True,
                message='Tracking was interrupted. Start a new analysis to retry.')
