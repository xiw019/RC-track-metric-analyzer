"""Exercise a practice journal and online backup with real SQLite files."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
from hashlib import sha256
from pathlib import Path
import sqlite3
from statistics import median
import struct
import sys
import tempfile
from threading import Event
from time import perf_counter, sleep

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from practice_journal import read_history
from src.domain.activity import ActivitySession
from src.web.routes.live import StintMove
from src.web.services.vehicle_directory import VehicleDirectory
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
from src.web.services.vehicle_library import VehicleLibrary
import timed_run


SESSION = 'a' * 24
SECONDS = 360
HZ = 20
COMMITS = 30


def practice_fixture(workspace, runs, cars):
    """Seed a disposable journal through the regular admission and correction paths."""
    if workspace.catalogue.path.exists():
        raise FileExistsError('Use a fresh disposable library.')
    workspace.catalogue.save(ActivitySession(SESSION, 'Practice', date(2026, 1, 1)))
    store = PracticeStore(workspace, SESSION)
    store.prepare()
    with workspace.catalogue.transaction(write=True) as db:
        directory = VehicleDirectory(db, workspace, SESSION)
        target = directory.save_name(None, 'Reference car')
        directory.ensure_number(target)
    for n in range(runs):
        run, stints = None, []
        for car in range(cars):
            run, stint, _ = timed_run.admit(store, run, 0, vehicle=car + 2 if n else None)
            stints.append(stint)
        with workspace.catalogue.transaction(write=True) as db:
            for car, stint in enumerate(stints):
                db.executemany('INSERT INTO positions VALUES(?,?,?,?,?,?)',
                               ((stint, i / HZ, (i + car) % 1100 + .52, (i + car) % 600 + .78, 21.7, 13.2)
                                for i in range(SECONDS * HZ)))
                db.executemany('INSERT INTO passages VALUES(?,?,?,10)',
                               ((stint, lap, lap * 10) for lap in range(1, SECONDS // 10 + 1)))
            db.execute('UPDATE stints SET seen=? WHERE run=?', (SECONDS, run))
        timed_run.finish(store, run, 'stopped', leaving=stints)
        VehicleLibrary(workspace, SESSION).move([StintMove(stint=stints[0], previous=2, target=target, revision=0)])
    return store


def digest(catalogue):
    """Compare every historical position with bounded memory."""
    pack = struct.Struct('<24s5d').pack
    result = sha256()
    with catalogue.transaction() as db:
        cursor = db.cursor()
        cursor.row_factory = None
        for key, at, x, y, w, h in cursor.execute("""
                SELECT CAST(stint AS BLOB), at, x, y, width, height FROM positions
                WHERE stint IN (SELECT id FROM stints WHERE reason='stopped')
                ORDER BY stint, at"""):
            result.update(pack(key, at, x, y, w, h))
    return result.digest()


def replay(store, keys, start):
    if not start.wait(10):
        raise TimeoutError('Snapshot did not start.')
    times = []
    for i in range(100):
        begin = perf_counter()
        lo = (i * 37) % (SECONDS - 60)
        with store.catalogue.transaction() as db:
            rows = db.execute("""SELECT at, x, y, width, height FROM positions
                               WHERE stint=? AND at>=? AND at<? ORDER BY at""",
                              (keys[i % len(keys)], lo, lo + 60)).fetchall()
        times.append((perf_counter() - begin) * 1000)
        if len(rows) != 60 * HZ or rows[0][0] != lo or rows[-1][0] != lo + 60 - 1 / HZ:
            raise AssertionError('Incomplete range.')
        if i % 10 == 0:
            latest = read_history(store)[-1]
            if len(latest['laps']) != latest['seen']:
                raise AssertionError('History mixed two commits.')
    return times


def write(store, stint, start, first):
    if not start.wait(10):
        raise TimeoutError('Snapshot did not start.')
    times = []
    for lap in range(1, COMMITS + 1):
        for i in range(HZ):
            store.sample(stint, lap - 1 + (i + 1) / HZ, (1, 2, 3, 4))
        begin = perf_counter()
        store.flush(lap=(stint, lap, lap, 1))
        times.append((perf_counter() - begin) * 1000)
        first.set()
        sleep(.02)
    return times


def snapshot(source, copy, start, first):
    """Let the writer commit between backup steps without pinning a read transaction."""
    begin = perf_counter()

    def progress(status, remaining, total):
        if perf_counter() - begin > 30:
            raise TimeoutError('The backup could not finish during writes.')
        if not start.is_set():
            if not remaining:
                raise AssertionError('The backup needs multiple steps.')
            start.set()
            if not first.wait(5):
                raise TimeoutError('The first concurrent commit failed.')

    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.touch(exist_ok=False)
    with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as reader:
        with closing(sqlite3.connect(copy)) as target:
            pages = reader.execute('PRAGMA page_count').fetchone()[0]
            reader.backup(target, pages=max(1, min(256, pages // 4)), progress=progress, sleep=.01)
    return perf_counter() - begin


def exercise(runs, cars):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source = ActivityWorkspace(RecordingStore(root / 'source'), 'local')
        restored = ActivityWorkspace(RecordingStore(root / 'restored'), 'local')
        store = practice_fixture(source, runs, cars)
        path = source.catalogue.path
        size = path.stat().st_size
        evidence = digest(source.catalogue)
        begin = perf_counter()
        PracticeStore.recover_library(source)
        recovery = (perf_counter() - begin) * 1000
        reopened = path.stat().st_size
        history = read_history(store)
        if len(history) != runs * cars or sum(r['revision'] for r in history) != runs:
            raise AssertionError('Incomplete history after recovery.')
        for row in history:
            if row['tracks'][0]['method'] not in ('new', 'recall') or len(row['laps']) != SECONDS // 10:
                raise AssertionError('Lost track or laps.')
        store.prepare()
        if read_history(store) != history:
            raise AssertionError('Identity changed on second open.')

        run, stint, number = timed_run.admit(store, None, 0)
        if number != cars + 2:
            raise AssertionError('A historical number was recycled.')
        start, first = Event(), Event()
        store.start_stream()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                ranges = pool.submit(replay, store, [r['id'] for r in history], start)
                writes = pool.submit(write, store, stint, start, first)
                elapsed = snapshot(path, restored.catalogue.path, start, first)
                reads, commits = ranges.result(), writes.result()
            timed_run.finish(store, run, 'stopped', leaving=[stint])
        finally:
            store.stop_stream()

        copy = PracticeStore(restored, SESSION)
        PracticeStore.recover_library(restored)
        saved = read_history(copy)
        PracticeStore.recover_library(restored)
        if saved[:-1] != history or read_history(copy) != saved:
            raise AssertionError('Recovery changed historical records.')
        latest = saved[-1]
        laps = len(latest['laps'])
        if latest['reason'] != 'interrupted' or not 1 <= laps <= COMMITS or latest['seen'] != laps:
            raise AssertionError('Invalid capture boundary.')
        with restored.catalogue.transaction() as db:
            if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok' or db.execute('PRAGMA foreign_key_check').fetchone():
                raise AssertionError('Invalid backup.')
            positions = db.execute('SELECT count(*) FROM positions WHERE stint=?', (stint,)).fetchone()[0]
        if positions != laps * HZ or digest(restored.catalogue) != evidence:
            raise AssertionError('Position mismatch.')
        finished = read_history(store)[-1]
        if finished['reason'] != 'stopped' or len(finished['laps']) != COMMITS:
            raise AssertionError('Live capture lost laps.')
        if (latest['laps'] != finished['laps'][:laps] or latest['tracks'] != finished['tracks']
                or latest['vehicle_id'] != finished['vehicle_id']
                or restored.catalogue.get(SESSION) != source.catalogue.get(SESSION)):
            raise AssertionError('Backup disagrees with the original Session.')
        return dict(cars=cars, runs=runs, positions=runs * cars * SECONDS * HZ, bytes_before=size,
                    bytes_after=reopened, recovery_ms=round(recovery, 2), snapshot_s=round(elapsed, 3),
                    saved_laps=laps, median_read_ms=round(median(reads), 2), p95_read_ms=round(sorted(reads)[94], 2),
                    median_commit_ms=round(median(commits), 2), max_commit_ms=round(max(commits), 2))


if __name__ == '__main__':
    for vehicles in (2, 6):
        print(exercise(100, vehicles), flush=True)
