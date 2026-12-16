"""Isolated, single-user local launcher. No access to the regular account store."""
from pathlib import Path
import argparse
import json
import os
import sys
import threading
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
PORT = 8787
URL = f"http://127.0.0.1:{PORT}"


def running():
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(URL + '/api/health', timeout=1) as response:
            return json.load(response) == {'app': 'RC Track Studio', 'desktop': True}
    except (OSError, ValueError):
        return False


def show_when_ready():
    for _ in range(60):
        if running():
            webbrowser.open(URL)
            return
        time.sleep(.4)


def make_server(*, port=PORT, preview=False):
    if not preview and not (ROOT / "frontend/dist/index.html").exists():
        raise SystemExit("Build frontend first with npm ci and npm run build.")
    if (ROOT / "runtime").is_dir():
        sys.path.insert(0, str(ROOT / "runtime"))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    # The appearance model uses small matrices. Match the packaged defaults
    # without overriding a local choice of BLAS settings.
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    import uvicorn
    import cv2
    from src.web.api import create_api
    cv2.setNumThreads(4)
    if preview:
        os.environ["RC_STUDIO_DATA"] = str(ROOT / "local_data" / "preview")
    app = create_api(desktop=True, serve_frontend=not preview)
    return uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=port, proxy_headers=False, access_log=False,
        log_config=None, workers=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--open', action='store_true', help='Open the local UI when ready')
    args = parser.parse_args()
    if running():
        if args.open:
            webbrowser.open(URL)
        return
    server = make_server()
    if args.open:
        threading.Thread(target=show_when_ready, daemon=True).start()
    server.run()


if __name__ == '__main__':
    main()
