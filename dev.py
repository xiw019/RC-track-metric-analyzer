"""Run Studio locally, check a feature, or build a private Windows installer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "frontend"
API_PORT = 8790
WEB_PORT = 5173
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
GROUPS = {
    "tracking": "acceleration appearance bidirectional car_search hybrid_tracker joint_tracker mot "
                "motion_lock ort_detector reacquire rf_recovery tracking_engine traffic",
    "grid": "drivable grid_detection lens_calibration seam_detection tile_fit track_alignment",
    "metrics": "bird chrono frame_reader g_meter session_laps",
    "api": "studio_api activity activity_api track_library analysis_contract race_domain",
    "windows": "ai_install payload release windows_upgrade",
}


def interpreter():
    if importlib.util.find_spec("cv2") is None:
        for env in (ROOT / ".venv", Path(sys.prefix) / "envs" / "rc-tracker"):
            exe = env / ("bin/python" if os.name != "nt" else
                         "Scripts/python.exe" if env.name == ".venv" else "python.exe")
            if exe.is_file():
                return str(exe)
    return sys.executable


def run(*args, cwd=ROOT):
    subprocess.run(args, check=True, cwd=cwd)


def dependencies():
    if not (WEB / "node_modules/@vitejs/plugin-react/package.json").is_file():
        run(shutil.which("npm") or "npm", "ci", cwd=WEB)


def web():
    dependencies()
    npm = shutil.which("npm") or "npm"
    run(npm, "test", cwd=WEB)
    run(npm, "run", "build", cwd=WEB)


def browser():
    dependencies()
    run(shutil.which("npm") or "npm", "run", "build", cwd=WEB)
    for fixture in ("browser_fixture.py", "activity_browser_fixture.py"):
        subprocess.run([interpreter(), "-B", f"tests/{fixture}"], cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=str(ROOT)), check=True)


def engine(group):
    if group in GROUPS:
        modules = [f"test_{name}" for name in GROUPS[group].split()]
        # Run modules by name from tests so an installed package named tests cannot shadow them.
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        subprocess.run([interpreter(), "-B", "-m", "unittest", *modules],
                       cwd=ROOT / "tests", env=env, check=True)
    else:
        run(interpreter(), "-B", "-m", "unittest", "discover", "-s", "tests", "-v")


def api(path):
    with HTTP.open(f"http://127.0.0.1:{API_PORT}/api/{path}", timeout=1) as response:
        return json.load(response)


def serve():
    from desktop import make_server
    server = make_server(port=API_PORT, preview=True)

    def shutdown():
        sys.stdin.buffer.read(1)
        server.should_exit = True

    threading.Thread(target=shutdown, daemon=True).start()
    server.run()


@contextmanager
def backend():
    process = subprocess.Popen([interpreter(), "-B", __file__, "_api"], cwd=ROOT, stdin=subprocess.PIPE)
    try:
        for _ in range(200):
            if process.poll() is not None:
                raise RuntimeError("Studio API stopped during startup")
            try:
                if api("health") == {"app": "RC Track Studio", "desktop": True}:
                    break
            except OSError:
                pass
            time.sleep(.1)
        else:
            raise TimeoutError("Studio API did not start")
        yield process
    finally:
        process.stdin.close()
        process.wait(timeout=30)


def sources():
    paths = [ROOT / "desktop.py", *(ROOT / "src").rglob("*.py")]
    return {p: p.stat().st_mtime_ns for p in paths if p.is_file()}


def preview(open_browser):
    dependencies()
    for port in (API_PORT, WEB_PORT):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    vite = None
    try:
        while True:
            baseline = sources()
            with backend() as process:
                if vite is None:
                    command = ["node", "node_modules/vite/bin/vite.js", "--mode", "studio",
                               "--port", str(WEB_PORT), "--strictPort"]
                    if open_browser:
                        command.append("--open")
                    vite = subprocess.Popen(command, cwd=WEB, stdin=subprocess.PIPE)
                waiting = False
                while vite.poll() is None:
                    if process.poll() is not None:
                        raise RuntimeError("Studio API stopped")
                    time.sleep(.6)
                    if baseline == sources():
                        continue
                    try:
                        if not api("jobs"):
                            print("Reloading Studio API", flush=True)
                            break
                    except OSError:
                        continue
                    if not waiting:
                        print("Waiting for tracking to finish before reloading", flush=True)
                        waiting = True
                else:
                    raise SystemExit(vite.returncode)
    finally:
        if vite and vite.poll() is None:
            vite.terminate()
            vite.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="preview",
                        choices=["preview", "check", "web", "browser", "engine", *GROUPS, "pack"])
    parser.add_argument("--no-open", action="store_true", help="Keep the preview in the terminal")
    args = parser.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "4")
    if args.command == "preview":
        preview(not args.no_open)
    elif args.command == "pack":
        if sys.platform != "win32":
            parser.error("Build the Windows installer on Windows")
        dependencies()
        run(interpreter(), "-B", "apps/windows/build_studio.py", "--cache-runtime", "--output", "local_data/preview-build")
    elif args.command == "check":
        with ThreadPoolExecutor(max_workers=2) as pool:
            ui = pool.submit(web)
            core = pool.submit(engine, "engine")
            ui.result()
            core.result()
    elif args.command == "web":
        web()
    elif args.command == "browser":
        browser()
    else:
        engine(args.command)


if __name__ == "__main__":
    if sys.argv[1:] == ["_api"]:
        serve()
    else:
        try:
            main()
        except KeyboardInterrupt:
            pass
        except subprocess.CalledProcessError as exc:
            raise SystemExit(exc.returncode) from None
