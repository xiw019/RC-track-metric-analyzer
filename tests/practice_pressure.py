"""Compare paced FFmpeg capture under SQLite contention or a database page limit."""

import argparse
from contextlib import contextmanager
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from threading import Timer, current_thread
from time import monotonic
from unittest.mock import patch

import cv2

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pressure_trace import PressureTrace
from src.domain.activity import ActivitySession
from src.live.continuous import Continuous
from src.live.receiver import Receiver
from src.web.services.activity_catalogue import CatalogueUnavailable
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.practice_writer import Measurements, PracticeWriter
from src.web.services.recording_store import RecordingStore


def evidence(catalogue):
    """Normalize random Stint IDs by admission order and hash committed samples and laps."""
    digest = sha256()
    with catalogue.transaction() as db:
        for table, fields in [('positions', 'at,x,y,width,height'), ('passages', 'at,m.number,duration')]:
            digest.update(table.encode())
            for row in db.execute(f"""SELECT s.rowid, e.number AS vehicle, {fields} FROM stints s
                    JOIN assignments a ON a.car=s.id AND a.revision=0
                    JOIN practice_entries e ON e.session=a.session AND e.vehicle_id=a.vehicle
                    JOIN {table} m ON m.stint=s.id ORDER BY s.rowid,m.at"""):
                digest.update(repr(tuple(row)).encode())
        count, last = db.execute('SELECT count(*),max(at) FROM positions').fetchone()
        return dict(digest=digest.hexdigest(), samples=count, last=last,
                    laps=db.execute('SELECT count(*) FROM passages').fetchone()[0],
                    stints=db.execute('SELECT count(*) FROM stints').fetchone()[0],
                    entries=db.execute('SELECT count(*) FROM practice_entries').fetchone()[0])


class PressureStore(PracticeStore):
    """Hold a second SQLite write lock across one real measurement submission."""

    def __init__(self, workspace, delay, at):
        super().__init__(workspace, 'a' * 24)
        self.delay, self.at = delay, at
        self.release = self.prefix = None

    def flush(self, **kwargs):
        if self.prefix is None and self.pending and self.pending[-1][1] >= self.at:
            self.writer.check(wait=True)
            self.prefix = evidence(self.catalogue)
            if self.delay:
                lock = sqlite3.connect(self.catalogue.path, check_same_thread=False)
                lock.execute('BEGIN IMMEDIATE')
                self.release = Timer(self.delay, lock.close)
                self.release.start()
        super().flush(**kwargs)


@contextmanager
def page_probe(store, full, checkpoint):
    """Match a failed write to the same transaction in an unrestricted replay."""
    if not full and checkpoint is None:
        yield
        return
    apply = Measurements.apply
    committed = 0

    def measure(batch, db):
        nonlocal committed
        # PressureStore drains earlier writes before arming the limit. Existing
        # pages can still hold more rows, so checkpoint each subsequent attempt.
        if full and store.prefix is not None:
            db.execute('PRAGMA max_page_count=1')
            store.prefix = evidence(store.catalogue)
        elif committed == checkpoint:
            store.prefix = evidence(store.catalogue)
        result = apply(batch, db)
        committed += 1
        return result

    with patch.object(Measurements, 'apply', measure):
        yield


class Replay(Receiver):
    timed_out = False

    def __init__(self, path, frame, paced):
        self.reader = current_thread()
        source = ['-nostdin', '-xerror', *(['-re'] if paced else []), '-i', str(path.resolve(strict=True))]
        self._start(None, frame, source, [], local=False)

    def stop(self):
        if current_thread() is not self.reader:
            self.timed_out = True
        super().stop()

    def drive(self, live):
        try:
            self.run()
        finally:
            start = monotonic()
            try:
                live.disconnect('stopped')
            finally:
                self.disconnect_ms = round((monotonic() - start) * 1000, 2)


def verify_clips(store):
    """Decode each saved clip through its reported final frame."""
    with store.catalogue.transaction() as db:
        names = db.execute('SELECT name FROM practice_clips ORDER BY rowid').fetchall()
    counts = []
    for name, in names:
        video = cv2.VideoCapture(str(store.workspace.clip_path(name)))
        try:
            count = 0
            while video.read()[0]:
                count += 1
            if not count or count != video.get(cv2.CAP_PROP_FRAME_COUNT):
                raise AssertionError('Could not decode the whole clip.')
            counts.append(count)
        finally:
            video.release()
    return counts


def verify_recovery(store, interrupted):
    if not interrupted:
        with store.catalogue.transaction() as db:
            if db.execute('SELECT 1 FROM stints WHERE reason IS NULL').fetchone():
                raise AssertionError('Disconnect left an open Stint.')
        store.end_run('stopped')
    PracticeStore.recover_library(store.workspace)
    result = evidence(store.catalogue)
    if interrupted and result != store.prefix:
        raise AssertionError('Recovery changed the last committed prefix.')
    with store.catalogue.transaction() as db:
        reason = db.execute('SELECT reason FROM practice_runs').fetchone()[0]
        if reason != ('interrupted' if interrupted else 'stopped') or db.execute(
                'SELECT 1 FROM stints WHERE reason IS NULL').fetchone():
            raise AssertionError('Run or Stint still open after recovery.')
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok' or db.execute(
                'PRAGMA foreign_key_check').fetchone():
            raise AssertionError('Catalogue integrity failure.')
    return reason, result


def capture(home, path, marks, fps, *, delay, at, paced=True, video=True, full=False, checkpoint=None):
    workspace = ActivityWorkspace(RecordingStore(Path(home)), 'local')
    store = PressureStore(workspace, delay, at)
    store.catalogue.save(ActivitySession(store.session, 'Pressure', date.today()))
    store.prepare()
    store.begin_run('all')
    live = Continuous(store, 'continuous' if video else 'data', camera='stream')
    live.arm(marks['area'], marks['finish'])
    trace = PressureTrace(fps)
    clock = sha256()

    def frame(index, seconds, image):
        trace.frame(seconds)
        clock.update(f'{index},{seconds!r}\n'.encode())
        ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError('Cannot encode a frame.')
        live.frame(seconds, image, jpeg.tobytes())

    interrupted = False
    receiver = Replay(path, frame, paced)
    try:
        with patch('src.web.services.practice_store.PracticeWriter', trace.writer), page_probe(store, full, checkpoint):
            receiver.drive(live)
    except CatalogueUnavailable as exc:
        expected = sqlite3.SQLITE_FULL if full else sqlite3.SQLITE_BUSY
        if getattr(exc.__cause__, 'sqlite_errorcode', None) != expected:
            raise
        interrupted = True
    finally:
        if store.release:
            store.release.join()
    if receiver.timed_out or (not interrupted and receiver.process.returncode):
        raise RuntimeError('Receiver timeout or FFmpeg failure.')
    if not store.prefix or not store.prefix['samples']:
        raise RuntimeError('Choose a pressure point after the first saved sample and before the last batch.')
    reason, result = verify_recovery(store, interrupted)
    report = trace.summary()
    if result['last'] != report['last_committed_at'] or report['pending_peak'] > PracticeWriter.capacity:
        raise AssertionError('Incorrect durable watermark or queue overflow.')
    if live.warning or (video and not live.clips.saved):
        raise AssertionError('Video could not be saved.')
    return dict(lock_seconds=delay, disconnect_ms=receiver.disconnect_ms, reason=reason, clock=clock.hexdigest(),
                clip_frames=verify_clips(store), evidence=result, prefix=store.prefix, **report)


def exhaustion(path, marks, fps, *, at, **options):
    with tempfile.TemporaryDirectory() as home:
        failed = capture(home, path, marks, fps, at=at, delay=0, full=True, **options)
    if not failed['failed_writes'] or failed['reason'] != 'interrupted':
        raise AssertionError('The writer did not exhaust SQLite pages. Choose an earlier pressure point.')
    with tempfile.TemporaryDirectory() as home:
        control = capture(home, path, marks, fps, at=at, delay=0, checkpoint=failed['writes'], **options)
    if control['failed_writes'] or control['writes'] <= failed['writes'] or control['prefix'] != failed['evidence']:
        raise AssertionError('Exhaustion did not preserve exactly the unrestricted pre-failure checkpoint.')
    yield control
    yield dict(failed, sqlite_error='SQLITE_FULL')


def compare(path, marks, fps, *, at=5., delay=1.5, **options):
    def trial(seconds):
        with tempfile.TemporaryDirectory() as home:
            return capture(home, path, marks, fps, delay=seconds, at=at, **options)

    control = trial(0)
    if control['failed_writes']:
        raise AssertionError('Failed to establish an uncontended control.')
    yield control
    slow = trial(delay)
    if delay <= 0 or slow['failed_writes'] or slow['max_write_ms'] < delay * 1000 * .8:
        raise AssertionError('The writer did not experience the expected recoverable delay.')
    if any(control[k] != slow[k] for k in ('clock', 'prefix', 'evidence', 'reason', 'clip_frames')):
        raise AssertionError('Contention changed timestamps, timing evidence or decoded frame counts.')
    yield slow
    failed = trial(4.5)
    if failed['reason'] != 'interrupted' or not failed['failed_writes'] or failed['evidence'] != control['prefix']:
        raise AssertionError('Expected writer timeout and recovery at the control checkpoint.')
    yield failed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('marks', type=Path, help='JSON with area and finish in receiver pixels')
    parser.add_argument('--at', type=float, default=5., help='First sample batch at or after this PTS')
    parser.add_argument('--full', action='store_true', help='Compare SQLite page exhaustion with a clean replay')
    args = parser.parse_args()
    video = cv2.VideoCapture(str(args.video.resolve(strict=True)))
    fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    if fps <= 0:
        parser.error('Cannot read the video rate.')
    run = exhaustion if args.full else compare
    for trial in run(args.video, json.loads(args.marks.read_text()), fps, at=args.at):
        print(json.dumps(trial, allow_nan=False), flush=True)
