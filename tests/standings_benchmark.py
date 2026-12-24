"""Time the Session standings read path in a fresh catalogue, independent of inference."""

from datetime import date
import json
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
from src.web.services import measurement_index
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.recording_store import RecordingStore
from src.web.services.run_results import standings


def seed(workspace, count, published):
    asset = workspace.store.asset_id('shared.mp4')
    runs = tuple(Run(str(i), f'Run {i}', sources=(SourceLink(f'{i:024x}', asset),))
                 for i in range(1, count + 1))
    workspace.catalogue.save(ActivitySession('visit', 'Racing', date(2026, 1, 1), runs=runs))
    # All views pin the same offline asset. Only the evidence is on disk.
    with workspace.catalogue.transaction(write=True) as db:
        db.executemany("INSERT INTO recording_views VALUES (?,?,'shared.mp4',999,10,0,8999)",
                       ((run.sources[0].id, asset) for run in runs))
    reports = []
    for run in runs:
        link = run.sources[0].id
        folder = workspace.home / 'studio' / link
        folder.mkdir(parents=True)
        if published:
            car = dict(id=1, name='Racer', samples=[dict(frame=0), dict(frame=8999)])
            tracks = dict(video=dict(id=link, fps=30), start_frame=0, end_frame=8999, cars=[car])
            (folder / 'tracks.json').write_text(json.dumps(tracks), encoding='utf8')
            reports.append(workspace.store.report_source('tester', 'visit', run.id, link))
    if published:
        laps = [dict(number=i, duration=15, start=(i - 1) * 15, end=i * 15, estimated=False)
                for i in range(1, 21)]
        facts = dict(cars=[dict(track=1, name='Racer', laps=laps)], fps=30, has_finish=True)
        with workspace.catalogue.transaction(write=True) as db:
            for report in reports:
                measurement_index.publish(db, report, report.report_versions(), json.dumps(facts))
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
