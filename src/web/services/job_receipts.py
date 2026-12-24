"""Durable checkpoints for jobs tied to a Run. Never replay a request on startup."""

from dataclasses import asdict
import json
import logging

from .activity_catalogue import ActivityCatalogue, CatalogueUnavailable, has_table
from . import measurement_index
from .recording_store import Recording, RecordingStore, TracksChanged


def admit(recording: Recording, snapshot, setup, tracks, limit):
    with ActivityCatalogue(recording.owner_root).transaction(write=True) as db:
        db.execute('''CREATE TABLE IF NOT EXISTS tracking_receipts (
            id TEXT PRIMARY KEY, source TEXT NOT NULL, binding TEXT NOT NULL,
            setup TEXT NOT NULL, tracks TEXT NOT NULL, snapshot TEXT NOT NULL,
            candidate TEXT)''')
        db.execute('INSERT INTO tracking_receipts VALUES(?,?,?,?,?,?,NULL)',
                   (snapshot['id'], recording.video_id, json.dumps(asdict(recording.source)),
                    setup, tracks, json.dumps(snapshot)))
        db.execute('''DELETE FROM tracking_receipts WHERE rowid IN
                      (SELECT rowid FROM tracking_receipts ORDER BY rowid DESC LIMIT -1 OFFSET ?)''',
                   (limit,))


def prepare(recording, job_id, candidate):
    """Pin the staged file's generation before rename, including byte-identical reruns."""
    version = recording.artifact_version(str(candidate.relative_to(recording.folder)))
    if version == 'none':
        raise CatalogueUnavailable('Tracking output is missing.')
    with ActivityCatalogue(recording.owner_root).transaction(write=True) as db:
        changed = db.execute('UPDATE tracking_receipts SET candidate=? WHERE id=?', (version, job_id))
        if changed.rowcount != 1:
            raise CatalogueUnavailable('Could not save the tracking result reference.')
        measurement_index.stage(db, recording.video_id, candidate, version)
    return version


def finish(recording, snapshot):
    try:
        with ActivityCatalogue(recording.owner_root).transaction(write=True) as db:
            return db.execute('UPDATE tracking_receipts SET snapshot=? WHERE id=?',
                              (json.dumps(snapshot), snapshot['id'])).rowcount == 1
    except CatalogueUnavailable:
        # A successful file rename is final. A later read can still verify the staged generation.
        logging.getLogger(__name__).warning('Tracking receipt update failed for %s', snapshot['id'], exc_info=True)
        return False


def read(store: RecordingStore, owner, *, job_id=None, recording=None, unsaved=None):
    """Called under the publication lock only for a job this worker is no longer running."""
    catalogue = ActivityCatalogue(store.data_root / 'users' / owner)
    with catalogue.transaction() as db:
        if not has_table(db, 'tracking_receipts'):
            return None
        if job_id is not None:
            row = db.execute('SELECT * FROM tracking_receipts WHERE id=?', (job_id,)).fetchone()
        else:
            row = db.execute('SELECT * FROM tracking_receipts WHERE source=? ORDER BY rowid DESC LIMIT 1',
                             (recording.video_id,)).fetchone()
        if not row:
            return None
        job = json.loads(row['snapshot'])
        binding = json.loads(row['binding'])
    source = catalogue.recording(row['source'])
    if not source or binding != asdict(source) or (recording and recording.source != source):
        return None
    # A final write may have failed. Its public status is subject to the same
    # binding, archive and retention checks as the durable admission record.
    if unsaved and (owner, row['id']) in unsaved:
        return unsaved[owner, row['id']].copy()
    if job['status'] in ('cancelled', 'error'):
        return job
    if row['candidate']:
        report = store.report_source(owner, source.session_id, source.run_id, row['source'])
        if report.source != source:
            return None
        current = report.tracks_version()
        if current.partition(':')[0] == row['candidate']:
            return dict(job, status='done', message='Tracking complete', progress=1,
                        tracks_version=current)
        if job['status'] == 'done' or current != row['tracks']:
            job.pop('tracks_version', None)
            return dict(job, status='error', conflict='tracks', message=TracksChanged().detail)
    # A queued row without a matching committed generation means the worker died.
    # The previous report is still readable, but it cannot complete this job.
    return dict(job, status='error', interrupted=True,
                message='Tracking was interrupted. Start a new analysis to retry.')
