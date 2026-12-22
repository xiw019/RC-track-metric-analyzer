"""Replay eight hours of synthetic timing writes in a private temporary library."""

from datetime import date
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from src.domain.activity import ActivitySession
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
from src.web.services.run_analysis import RunAnalysis


def exercise(root):
    started = perf_counter()
    workspace = ActivityWorkspace(RecordingStore(root), 'local')
    session = 'a' * 24
    workspace.catalogue.save(ActivitySession(session, 'Storage trial', date.today()))
    store = PracticeStore(workspace, session)
    store.prepare()
    store.begin_run('all')
    run = store.run.id
    store.start_stream()
    vehicles = [None] * 3
    try:
        for interval in range(96):
            start = interval * 300
            stints = []
            for index, vehicle in enumerate(vehicles):
                _, stint, vehicles[index] = store.admit(None, start, {}, vehicle)
                stints.append(stint)
            for second in range(300):
                for frame in range(15):
                    at = start + second + frame / 15
                    for index, stint in enumerate(stints):
                        store.sample(stint, at, (frame, index, 10, 10))
                if (second + 1) % 10 == 0:
                    for stint in stints:
                        store.flush(lap=(stint, (second + 1) // 10, start + second + 1, 10.))
                else:
                    store.checkpoint(at)
            store.flush(leaving=stints, reason='absent')
    finally:
        store.stop_stream()
    store.end_run('stopped')
    reopened = ActivityWorkspace(RecordingStore(root), 'local')
    reader = RunAnalysis(reopened, session, run)
    with reopened.catalogue.transaction() as db:
        assert db.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
        count = db.execute('SELECT COUNT(*) FROM positions').fetchone()[0]
        assert count == 8 * 3600 * 15 * 3
    cursor = 0
    laps = set()
    while True:
        page = reader.summary(cursor)
        assert page['reason'] == 'stopped'
        assert len(page['entries']) == 288
        for lap in page['laps']:
            assert lap['cursor'] > cursor and lap['duration'] == 10
            cursor = lap['cursor']
            laps.add((lap['stint'], lap['number']))
        if not page['more']:
            break
    assert len(laps) == 8640
    for entry in page['entries'][::48]:
        assert len(reader.trace(entry['id'], 1)['points']) == 151
    timings = []
    for _ in range(200):
        before = perf_counter()
        assert not reader.summary(cursor)['laps']
        timings.append(1000 * (perf_counter() - before))
    print(f"{count} positions, {len(laps)} laps, 288 Stints, quick check passed")
    print(f"Summary median {median(timings):.2f} ms, p95 {sorted(timings)[189]:.2f} ms")
    print(f"Elapsed {perf_counter() - started:.1f} s")


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        exercise(Path(folder))
