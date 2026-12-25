"""Local API for the React workspace (one process, one worker, one owner)."""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..core.acceleration import probe_device
from .routes.activities import register_activities
from .routes.calibration import register_calibration
from .routes.exports import register_exports
from .routes.live import register_live
from .routes.recordings import register_recordings
from .routes.results import register_results
from .routes.track_library import register_track_library
from .routes.tracking import register_tracking
from .routes.vehicles import register_vehicles
from .services.recording_store import RecordingStore
from .services.result_service import ResultService
from .services.tracking_jobs import TrackingJobs

ROOT = Path(__file__).resolve().parents[2]


def local_owner() -> str:
    """Every request belongs to the one local owner. Services key each library by its owner."""
    return 'local'


def create_api(
    data_root: Path | None = None,
    *,
    frontend_dir: Path | None = None,
    serve_frontend: bool = True,
) -> FastAPI:
    store = RecordingStore(Path(data_root or os.environ.get('RC_STUDIO_DATA', ROOT / 'local_data')))
    results = ResultService(store)
    queue = TrackingJobs(store, results)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            live.close()
            queue.shutdown()

    app = FastAPI(title='RC Track Studio', lifespan=lifespan)
    app.state.stop_previews = threading.Event()

    @app.middleware('http')
    async def local_origin(request: Request, call_next):
        # Same-origin requests from this computer only. No permissive CORS or public listener.
        if (
            not request.client
            or request.client.host not in {'127.0.0.1', '::1'}
            or request.url.hostname not in {'127.0.0.1', 'localhost'}
            or request.headers.get('sec-fetch-site') in {'cross-site', 'same-site'}
            and request.url.path != '/'
        ):
            return Response('This workspace is local only.', status_code=403)
        origin = request.headers.get('origin')
        if (
            request.method not in {'GET', 'HEAD', 'OPTIONS'}
            and origin
            and origin.rstrip('/') != str(request.base_url).rstrip('/')
        ):
            return Response('Cross-origin request rejected', status_code=403)
        response = await call_next(request)
        # A failed source read can become valid again on restore or reconnect.
        if response.status_code >= 400 and request.url.path.startswith('/api/videos/'):
            response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Cross-Origin-Resource-Policy'] = 'same-origin'
        return response

    @app.get('/api/device')
    def device_info():
        return probe_device()

    @app.get('/api/health')
    def health():
        # The launcher recognises a running Studio by this exact reply.
        return {'app': 'RC Track Studio', 'desktop': True}

    register_recordings(app, local_owner, store, results)
    register_activities(app, local_owner, store, queue, results)
    live = register_live(app, local_owner, store, queue)
    register_vehicles(app, local_owner, store, live)
    register_track_library(app, local_owner, store)
    register_calibration(app, local_owner, store, results)
    register_tracking(app, local_owner, store, queue)
    register_results(app, local_owner, store, queue, results)
    register_exports(app, local_owner, results)

    dist = Path(frontend_dir or ROOT / 'frontend/dist')
    if serve_frontend and dist.exists():
        app.mount('/assets', StaticFiles(directory=dist / 'assets'), name='assets')

        @app.get('/calibration-board.svg')
        def board():
            return FileResponse(dist / 'calibration-board.svg', media_type='image/svg+xml')

        @app.get('/')
        def index():
            # The desktop origin survives upgrades. Only hashed assets are reusable.
            return FileResponse(dist / 'index.html', headers={'Cache-Control': 'no-store'})

    return app
