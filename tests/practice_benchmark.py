"""Run a disposable practice migration and online backup with real SQLite files."""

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
from unittest.mock import patch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.domain.activity import ActivitySession, Run
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore


SESSION = 'a' * 24
SECONDS = 360
HZ = 20
COMMITS = 30


def legacy_fixture(workspace, runs, cars):
    """Model an older catalogue with a rowid position table and no identity tables."""
    if workspace.catalogue.path.exists():
        raise FileExistsError('Use a fresh disposable library.')
    items = tuple(Run(f'{n:024x}', f'Run {n + 1}') for n in range(runs))
    workspace.catalogue.save(ActivitySession(SESSION, 'Practice', date(2026, 1, 1), runs=items))
    store = PracticeStore(workspace, SESSION)
    with workspace.catalogue.transaction(write=True) as db:
        db.execute("""CREATE TABLE positions (stint TEXT, at REAL, x REAL, y REAL,
                   width REAL, height REAL, PRIMARY KEY(stint, at))""")
    with patch('src.web.services.practice_identity.install'):
        store.prepare()
    with workspace.catalogue.transaction(write=True) as db:
        for n, run in enumerate(items):
            db.execute("""INSERT INTO practice_runs(id,session,started,marks,reason)
                       VALUES(?,?,0,'{}','stopped')""", (run.id, SESSION))
            for car in range(cars):
                stint = f'{n * cars + car:024x}'
                db.execute("INSERT INTO stints VALUES(?,?,?,0,?,'null','stopped')",
                           (stint, run.id, car + 1, SECONDS))
                db.executemany('INSERT INTO positions VALUES(?,?,?,?,?,?)',
                               ((stint, i / HZ, (i + car) % 1100 + .52, (i + car) % 600 + .78, 21.7, 13.2)
                                for i in range(SECONDS * HZ)))
                db.executemany('INSERT INTO passages VALUES(?,?,?,10)',
                               ((stint, lap, lap * 10) for lap in range(1, SECONDS // 10 + 1)))
                if car == 0:
                    db.execute('INSERT INTO assignments(stint,previous,vehicle) VALUES(?,?,1)', (stint, cars + 1))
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


def replay(store, count, start):
    if not start.wait(10):
        raise TimeoutError('Snapshot did not start.')
    times = []
    for i in range(100):
        begin = perf_counter()
        lo = (i * 37) % (SECONDS - 60)
        with store.catalogue.transaction() as db:
            rows = db.execute("""SELECT at, x, y, width, height FROM positions
                               WHERE stint=? AND at>=? AND at<? ORDER BY at""",
                              (f'{i % count:024x}', lo, lo + 60)).fetchall()
        times.append((perf_counter() - begin) * 1000)
        if len(rows) != 60 * HZ or rows[0][0] != lo or rows[-1][0] != lo + 60 - 1 / HZ:
            raise AssertionError('Incomplete range.')
        if i % 10 == 0:
            latest = store.history()[-1]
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
        store = legacy_fixture(source, runs, cars)
        path = source.catalogue.path
        size = path.stat().st_size
        evidence = digest(source.catalogue)
        begin = perf_counter()
        PracticeStore.recover_library(source)
        migration = (perf_counter() - begin) * 1000
        migrated = path.stat().st_size
        history = store.history()
        if len(history) != runs * cars or sum(len(r['corrections']) for r in history) != runs:
            raise AssertionError('Incomplete history after migration.')
        for row in history:
            if row['tracks'][0]['method'] != 'legacy' or len(row['laps']) != SECONDS // 10:
                raise AssertionError('Lost track or laps.')
        store.prepare()
        if store.history() != history:
            raise AssertionError('Identity changed on second open.')

        run, stint, number = store.admit(None, 0, {})
        if number != cars + 2:
            raise AssertionError('A historical number was recycled.')
        start, first = Event(), Event()
        store.start_stream()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                ranges = pool.submit(replay, store, runs * cars, start)
                writes = pool.submit(write, store, stint, start, first)
                elapsed = snapshot(path, restored.catalogue.path, start, first)
                reads, commits = ranges.result(), writes.result()
            store.flush(leaving=[stint], reason='stopped', run=run)
        finally:
            store.stop_stream()

        copy = PracticeStore(restored, SESSION)
        PracticeStore.recover_library(restored)
        saved = copy.history()
        PracticeStore.recover_library(restored)
        if saved[:-1] != history or copy.history() != saved:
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
        finished = store.history()[-1]
        if finished['reason'] != 'stopped' or len(finished['laps']) != COMMITS:
            raise AssertionError('Live capture lost laps.')
        if (latest['laps'] != finished['laps'][:laps] or latest['tracks'] != finished['tracks']
                or latest['vehicle_id'] != finished['vehicle_id']
                or restored.catalogue.get(SESSION) != source.catalogue.get(SESSION)):
            raise AssertionError('Backup disagrees with the original Session.')
        return dict(cars=cars, runs=runs, positions=runs * cars * SECONDS * HZ, bytes_before=size,
                    bytes_after=migrated, migration_ms=round(migration, 2), snapshot_s=round(elapsed, 3),
                    saved_laps=laps, median_read_ms=round(median(reads), 2), p95_read_ms=round(sorted(reads)[94], 2),
                    median_commit_ms=round(median(commits), 2), max_commit_ms=round(max(commits), 2))


if __name__ == '__main__':
    for vehicles in (2, 6):
        print(exercise(100, vehicles), flush=True)
