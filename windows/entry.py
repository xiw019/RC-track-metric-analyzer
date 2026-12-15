"""Private process owned by the RC Track Studio desktop window on Windows and macOS."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import traceback

APP = Path(__file__).resolve().parent
PYTHON = APP.parent / 'python'
FFMPEG = PYTHON / ('ffmpeg.exe' if sys.platform == 'win32' else 'bin/ffmpeg')
for folder in ("ai", "ort"):
    package = APP.parent / folder
    if package.is_dir():
        sys.path.insert(0, str(package))
sys.path.insert(0, str(APP))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['RC_FFMPEG'] = str(FFMPEG)
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'


def build():
    import cv2
    from src.web.api import create_api
    cv2.setNumThreads(4)
    app = create_api(desktop=True)
    if not (APP / 'frontend/dist/index.html').is_file() or not FFMPEG.is_file():
        raise RuntimeError('Missing interface or video runtime.')
    return app


async def run():
    import uvicorn
    from fastapi.responses import Response
    app = build()
    token = secrets.token_hex(32)

    @app.middleware('http')
    async def require_desktop(request, call_next):
        if not secrets.compare_digest(request.cookies.get('rc_window', '').encode(), token.encode()):
            return Response('Open this session in RC Track Studio.', status_code=403)
        return await call_next(request)

    # Bind first, then communicate the actual endpoint over the parent pipe.
    # A stable preferred origin keeps the per-user overlay preferences.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            # Elsewhere a recently closed connection would block the preferred port
            # after a restart. This does not allow sharing it with a live listener.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('127.0.0.1', 18787))
        except OSError:
            sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        config = uvicorn.Config(app, host='127.0.0.1', port=port,
                                access_log=False, log_config=None, proxy_headers=False,
                                loop='asyncio', http='h11', ws='none', timeout_graceful_shutdown=6)
        server = uvicorn.Server(config)

        def parent_pipe():
            try:
                sys.stdin.buffer.readline()
            finally:
                # Signal before Uvicorn waits for outstanding preview requests.
                app.state.stop_previews.set()
                server.should_exit = True

        threading.Thread(target=parent_pipe, daemon=True).start()
        task = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started and not task.done():
            await asyncio.sleep(.025)
        if server.started:
            print('READY', port, token, flush=True)
        await task


if __name__ == '__main__':
    if '--check' in sys.argv:
        import cv2
        import uvicorn
        from src.core.rf_recovery import available
        app = build()
        assert callable(getattr(cv2, 'TrackerCSRT_create', None))
        detection = available()
        if not detection and '--without-rf-detr' not in sys.argv:
            raise RuntimeError("The offline RF-DETR runtime is incomplete.")
        print("OK", len(app.routes), "routes, RF-DETR", "available" if detection else "not included")
    else:
        try:
            # WebView cancels open video requests on seeks. A selector handles
            # those socket closes without repeated Windows pipe errors in the log.
            with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                runner.run(run())
        except Exception:
            traceback.print_exc()
            sys.exit(1)
