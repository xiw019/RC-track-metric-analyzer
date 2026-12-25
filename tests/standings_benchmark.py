"""Time the Session standings read path in a fresh catalogue, independent of inference."""

from datetime import date
from pathlib import Path
import sqlite3
from statistics import median, quantiles
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.domain.activity import ActivitySession, Run, SourceLink
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.recording_store import RecordingStore
from src.web.services.run_results import standings


def seed(workspace, count, published):
    asset = workspace.store.asset_id('shared.mp4')
    runs = tuple(Run(str(i), f'Run {i}', sources=(SourceLink(f'{i:024x}', asset),))
                 for i in range(1, count + 1))
    workspace.catalogue.save(ActivitySession('visit', 'Racing', date(2026, 1, 1), runs=runs))
    links = [run.sources[0].id for run in runs]
    # Benchmark seeding: all views pin the same offline asset, and each published Run gets
    # the rows a tracking publication commits. Standings never open the samples file, so
    # none is written. Without a setup row the laps belong to setup revision 0.
    with workspace.catalogue.transaction(write=True) as db:
        db.executemany("INSERT INTO recording_views VALUES (?,?,'shared.mp4',999,10,0,8999)",
                       ((link, asset) for link in links))
        if published:
            db.executemany('INSERT INTO analysis(id, source, fps, laps_setup) VALUES(?,?,30,0)',
                           ((f'analysis-{link}', link) for link in links))
            db.executemany("INSERT INTO analysis_track(analysis, track, name, first, last) VALUES(?,1,'Racer',0,8999)",
                           ((f'analysis-{link}',) for link in links))
            db.executemany('INSERT INTO lap VALUES(?,1,?,?,15,?,0,0,NULL)',
                           ((f'analysis-{link}', i, i * 15, (i - 1) * 15) for link in links for i in range(1, 21)))
    return runs


def measure(count, published):
    with tempfile.TemporaryDirectory() as folder:
        workspace = ActivityWorkspace(RecordingStore(Path(folder)), 'tester')
        runs = seed(workspace, count, published)
        queries = []
        connect = sqlite3.connect

        def trace(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_trace_callback(queries.append)
            return db

        with patch.object(sqlite3, 'connect', trace):
            board = standings(workspace, 'visit')
        assert not board['pending'] and not board['damaged_names']
        entries = board['entries']
        assert [row['run'] for row in entries] == ([run.id for run in runs] if published else [])
        assert all(len(row['laps']) == 20 and row['name'] == 'Racer' for row in entries)
        times = []
        for _ in range(22):
            start = perf_counter()
            result = standings(workspace, 'visit')
            times.append((perf_counter() - start) * 1000)
            assert result == board
        samples = times[3:]
        reads = sum(sql.lstrip().upper().startswith(('SELECT', 'WITH')) for sql in queries)
        print(dict(runs=count, published=published, reads=reads, median_ms=round(median(samples), 2),
                   p90_ms=round(quantiles(samples, n=10)[-1], 2)), flush=True)


if __name__ == '__main__':
    print(sys.version, sqlite3.sqlite_version)
    for published in (False, True):
        for count in (1, 20, 240):
            measure(count, published)
