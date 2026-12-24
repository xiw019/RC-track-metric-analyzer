"""Run the built Studio against an isolated recording with two measured laps."""

from datetime import date
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time

import cv2
import numpy as np
import uvicorn

from src.web.services.activity_catalogue import CatalogueUnavailable
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.api import create_api
from src.web.services.recording_store import RecordingStore


def oval_measurement(store):
    width, height, fps, frames = 320, 180, 20, 390
    samples = []
    for frame in range(frames):
        # Start before the gate. Two different periods give a measurable gap.
        t = frame - 12.5
        turns = t / 160 if t < 160 else 1 + (t - 160) / 175
        x = 160 + 110 * math.sin(math.tau * turns)
        y = 90 - 55 * math.cos(math.tau * turns)
        samples.append(dict(frame=frame, observed=True, state='tracked', x=x, y=y,
                            bbox=[x - 5, y - 5, 10, 10]))
    video_id = store.asset_id('Oval.avi')
    video = dict(id=video_id, fps=fps, frames=frames, width=width, height=height, duration=frames / fps)
    car = dict(id=7, name='Amber', bbox=samples[0]['bbox'], samples=samples)
    return video_id, car, video


def seed(root: Path):
    store = RecordingStore(root)
    path = store.videos_dir('local') / 'Oval.avi'
    asset, car, video = oval_measurement(store)
    size = video['width'], video['height']
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), video['fps'], size)
    if not writer.isOpened():
        raise RuntimeError('Cannot write the browser fixture')
    try:
        for sample in car['samples']:
            image = np.full((video['height'], video['width'], 3), 55, dtype=np.uint8)
            cv2.circle(image, (round(sample['x']), round(sample['y'])), 5, (20, 210, 240), -1)
            writer.write(image)
    finally:
        writer.release()
    return asset, car, video


def save_oval(store, view, car, video):
    store.atomic_json(store.artifact('local', view, 'calibration.json'),
                      dict(points=[[10, 10], [310, 10], [310, 170], [10, 170]], width=6,
                           height=3.2, finish=[[160, 10], [160, 60]], use_grid=False, limits_checked=True))
    store.atomic_json(store.artifact('local', view, 'tracks.json'),
                      dict(video=dict(video, id=view), start_frame=0, end_frame=video['frames'] - 1, cars=[car]))


def measured_run(root, asset, car, video):
    store = RecordingStore(root)
    workspace = ActivityWorkspace(store, 'local')
    linked, _ = workspace.import_session('Oval practice', date(2026, 12, 17), asset)
    view = linked.runs[0].sources[0].id
    save_oval(store, view, car, video)


def trace_catalogue_errors(app):
    """Report contention without logging user IDs, file names or response bodies."""
    handle = app.exception_handlers[CatalogueUnavailable]

    async def report(request, exc):
        cause = exc.__cause__ or exc
        code = getattr(cause, 'sqlite_errorname', None) or getattr(cause, 'errno', None)
        elapsed = time.perf_counter() - request.scope['started']
        cursor = request.query_params.get('after', '')
        print('Catalogue 503', request.method, request.scope['route'].path,
              type(cause).__name__, code, f'{elapsed:.3f}s',
              'after', cursor if cursor.isdecimal() else '-', flush=True)
        return await handle(request, exc)

    app.add_exception_handler(CatalogueUnavailable, report)

    async def timed(scope, receive, send):
        scope['started'] = time.perf_counter()
        await app(scope, receive, send)

    return timed


def main(runner='frontend/tests/runDesk.mjs', setup=None, verify=None):
    with tempfile.TemporaryDirectory() as directory, socket.socket() as listener:
        os.environ['RC_STUDIO_DATA'] = directory
        fixture = seed(Path(directory))
        if setup:
            setup(Path(directory))
        else:
            measured_run(Path(directory), *fixture)
        listener.bind(('127.0.0.1', 0))
        url = f'http://127.0.0.1:{listener.getsockname()[1]}'
        app = create_api(desktop=True)
        server = uvicorn.Server(uvicorn.Config(trace_catalogue_errors(app), log_level='warning', ws='none'))
        worker = threading.Thread(target=server.run, kwargs={'sockets': [listener]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not worker.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError('Browser fixture server did not start')
                time.sleep(0.05)
            subprocess.run(['node', runner, url], check=True, timeout=180)
        finally:
            app.state.stop_previews.set()
            server.should_exit = True
            worker.join(20)
            if worker.is_alive():
                raise RuntimeError('Browser fixture server did not stop')
        if verify:
            verify(Path(directory))


if __name__ == '__main__':
    main()
