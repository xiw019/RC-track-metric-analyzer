"""Local authenticated API for the React workspace (one process / one worker)."""

from __future__ import annotations

import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..auth import UserManager
from ..core.acceleration import probe_device
from ..core.frame_reader import read_frames
from ..core.rf_recovery import available
from .measurements import analyse, matrix_for
from .routes.activities import register_activities
from .routes.calibration import register_calibration
from .routes.exports import register_exports
from .routes.live import register_live, register_vehicles
from .routes.recordings import register_recordings
from .routes.results import register_results
from .routes.track_library import register_track_library
from .routes.tracking import register_tracking
from .schemas import (
    Calibration,
    Credentials,
)
from .services.media import read_frame, tracked_range, video_metadata
from .services.recording_store import RecordingStore
from .services.result_service import ResultService
from .services.tracking_jobs import TrackingJobs

__all__ = [
    'Calibration',
    'analyse',
    'create_api',
    'matrix_for',
    'read_frame',
    'read_frames',
    'tracked_range',
    'video_metadata',
]

ROOT = Path(__file__).resolve().parents[2]


def create_api(
    data_root: Path | None = None,
    users_file: Path | None = None,
    frontend_dir: Path | None = None,
    *,
    desktop: bool = False,
    serve_frontend: bool = True,
) -> FastAPI:
    if desktop and (users_file or data_root):
        raise ValueError('Desktop mode uses its own isolated directory.')
    data_root = (
        Path(os.environ.get('RC_STUDIO_DATA', ROOT / 'local_data'))
        if desktop
        else Path(data_root or ROOT / 'data')
    )
    manager = None if desktop else UserManager(str(users_file or data_root / 'users.json'))
    sessions: dict[str, tuple[str, float]] = {}
    store = RecordingStore(data_root)
    queue = TrackingJobs(store)
    results = ResultService(store)
    live = None

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if live:
                live.close()
            queue.shutdown()

    app = FastAPI(title='RC Track Studio', lifespan=lifespan)
    app.state.stop_previews = threading.Event()

    @app.middleware('http')
    async def local_origin(request: Request, call_next):
        # Same-origin cookies only. No permissive CORS or public listener.
        if desktop and (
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

    def user(request: Request) -> str:
        if desktop:
            return 'local'
        token = request.cookies.get('rc_session', '')
        session = sessions.get(token)
        if not session or session[1] < time.time():
            sessions.pop(token, None)
            raise HTTPException(401, 'Sign in to your workspace.')
        return session[0]

    current_user = Depends(user)

    @app.post('/api/login')
    def login(body: Credentials, response: Response):
        if manager is None:
            raise HTTPException(404, 'Desktop mode has no account store.')
        with store.lock:
            ok, _message, _ = manager.login(body.username, body.password)
        if not ok:
            raise HTTPException(401, 'Invalid username or password.')
        token = secrets.token_urlsafe(32)
        sessions[token] = (body.username, time.time() + 12 * 3600)
        response.set_cookie('rc_session', token, httponly=True, samesite='strict', max_age=12 * 3600)
        return {'username': body.username}

    @app.get('/api/me')
    def me(username=current_user):
        return {'username': username, 'desktop': desktop, 'rf_detr': available()}

    @app.get('/api/device')
    def device_info(username=current_user):
        return probe_device()

    @app.get('/api/health')
    def health():
        return {'app': 'RC Track Studio', 'desktop': desktop}

    @app.post('/api/logout')
    def logout(request: Request, response: Response):
        sessions.pop(request.cookies.get('rc_session', ''), None)
        response.delete_cookie('rc_session')
        return {'ok': True}

    register_recordings(app, user, store)
    register_activities(app, user, store, queue, results)
    if desktop:
        live = register_live(app, user, store, queue)
    register_vehicles(app, current_user, store, live)
    register_track_library(app, user, store)
    register_calibration(app, user, store)
    register_tracking(app, user, store, queue)
    register_results(app, user, store, queue, results)
    register_exports(app, user, results)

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
