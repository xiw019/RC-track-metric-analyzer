# Build and test Studio

Read the [system architecture](Architecture.md) for runtime and data ownership. The [engineering handoff](../HANDOFF.md) covers the shipped baseline, open work and checks for each change.

See the [module guide and regression checks](Refactoring.md) for the editor, analysis renderer, API and tracking worker.

[Studio home](../README.MD) · [Practice session](Practice.md) · [Release process](../RELEASING.md)

## Daily development

Use Python 3.11 and Node.js 22.18 or later. In a fresh Python environment, install the development dependencies once. Run these commands from the repository root.

```powershell
python -m pip install -r requirements-dev.txt
python dev.py
```

On the configured Windows development machine, start with just `python dev.py`. If the active interpreter lacks OpenCV, the launcher checks the project virtual environment and then the local Conda environment named `rc-tracker`. The first launch installs the web dependencies if needed. Run `npm ci --prefix frontend` after changing the dependency lock.

Open [the development preview](http://127.0.0.1:5173/) to work on a feature. React refreshes components as you save. The API listens on port 8790 and restarts when you edit Python files in `src` or `desktop.py`. It waits for queued and running tracking jobs. Stop both services with Ctrl+C. The preview saves recordings in `local_data/preview/users/local/` and leaves the installed library alone.

### Choose a check

| Command | What it runs |
| --- | --- |
| `python dev.py web` | Frontend tests, TypeScript and a production build |
| `python dev.py browser` | Production build and two Chrome exercises in isolated libraries |
| `python dev.py tracking` | Car search, identity, tracking and recovery |
| `python dev.py grid` | Tile detection, lens and calibration |
| `python dev.py metrics` | Projection, lap timing and telemetry |
| `python dev.py api` | Video API, activity model, source isolation, track library and analysis contracts |
| `python dev.py windows` | Packaging, upgrade and version checks |
| `python dev.py engine` | Full Python suite |
| `python dev.py check` | Frontend and Python checks in parallel |
| `python dev.py pack` | Local Windows installer in `local_data/preview-build/` |

Use focused checks while editing. GitHub Actions runs the relevant checks on pushes and pull requests. Interface changes run on Linux. Engine, desktop and test changes run on Windows. Each workflow also has a manual trigger. New work cancels older runs for the same branch or pull request. The workflows have read access only. They never publish a release or upload footage, weights or installers.

Run `python dev.py browser` separately from `check`. Install Google Chrome on the test machine. The runner builds the interface before opening temporary libraries on private loopback ports. A generated oval recording provides two laps with different speeds. The first exercise checks playback, language persistence, units, telemetry and reopening a measured Run. The second covers the [activity workspace](ActivityWorkspace.md), including both drop targets, tracking, shared video links and a pinned layout revision. Neither needs a model or a personal recording. The frontend workflow also runs this command on Linux.

Only use `pack` on a configured [Windows build machine](#building-the-windows-app). The command runs the frontend build, runtime preparation and GPU archive checksum in parallel. It reuses compressed runtime files only after checking every name and file digest. It always rebuilds the app and verifies the finished archive. The local build does not install anything or update an existing release.

## Run Studio from source

Use a Python 3.11 environment, Node.js with npm and FFmpeg on your PATH. Build the React interface and start the local FastAPI server from the repository root.

```powershell
python -m pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
python desktop.py --open
```

| Local mode | Address | Session storage |
| --- | --- | --- |
| `python desktop.py --open` | [Local Studio](http://127.0.0.1:8787/) | `local_data/users/local/` |
| `python studio.py` | [Studio with accounts](http://127.0.0.1:8000/) | `data/users/<username>/` |

Both servers listen on localhost. Account mode uses `data/users.json` and each account's video library. Create an account with `python -c "from src.auth.users import UserManager; print(UserManager('data/users.json').register('name', 'password'))"`. After a successful rerun Studio keeps the prior result as `previous.json`.

Git excludes recordings, model checkpoints, installed runtimes and binaries. To enable CPU detection from source, install `onnxruntime` and supply `models/rf-detr-small/mini-z.onnx`. The build steps below cover exporting this model. CUDA requires compatible PyTorch, Torchvision, Transformers and Safetensors packages and the RF-DETR Small checkpoint. OpenCV tracking works without the model.

With local Studio running, use `python export_session.py` for the first available tracked Run source or `python export_session.py recording.mov` for a specific recording. If multiple Runs share the file, supply one of the source IDs shown by the command. Each export creates a new folder under `local_data/exports/` containing the private recording, an offline replay and telemetry files.

### Frontend development

Run `python studio.py`, then `npm run dev` inside `frontend`. Vite proxies `/api` to the local backend. For normal use, build the frontend and let FastAPI serve it from the same origin. From the repository root, run these checks with a Node version that supports TypeScript stripping.

```powershell
python -m unittest discover -s tests -v
node --experimental-strip-types --test frontend/tests/*.test.mjs
npm run build --prefix frontend
```

To edit the guide, start in `frontend/src/guide/QuickGuide.tsx`. The step order and prompts live in `flow.ts`. Open **Guide** without importing a recording to check the tile exercise and the speed chart. Sync the printed steps in `apps/guide/steps.txt` and the [illustrated exercise](Practice.md) before packaging.

### Project layout and releases

The engine lives in `src/` and the interface in `frontend/`. `apps/` only packages them. `apps/entry.py` starts the engine inside both desktop apps, `apps/common.py` stages the same files for each build, and `apps/windows` and `apps/macos` hold the native window, installer and build script for each platform. The user guide in each app is assembled from the shared steps in `apps/guide/steps.txt` and a short platform part. Both platforms share the version in `VERSION`. See [RELEASING.md](../RELEASING.md) for branches, tags and how each platform is released.

### Building the Windows app

For the first 0.4.8 build, regenerate the runtime. The earlier Windows bundle excluded SQLite. The runtime probe now writes and reopens a temporary database using both Python executables with an isolated search path. Confirm the extracted installer can also create and reopen a Session before publishing.

On the configured Windows development machine install the frontend dependencies with `npm ci` in `frontend`. Use the project's x64 Conda Python 3.11 from the repository root. Supply the local RF-DETR Small checkpoint under `models/rf-detr-small`, the Transformers runtime under `runtime`, and the base Python ONNX Runtime package. These large inputs are outside Git.

```powershell
python -I -B apps/windows/package_runtime.py
python -I -B apps/export_onnx.py
# Optional NVIDIA pack. Build it first so setup can verify the matching ZIP.
python -I -B apps/windows/package_ai.py
python -I -B apps/windows/build_studio.py --skip-runtime
```

The final build stages ONNX automatically. The script reads the pinned Microsoft.Web.WebView2 1.0.4402.50 NuGet package from Downloads or `--sdk`, and uses the .NET Framework C# compiler. See `apps/windows/package_runtime.py` for native dependencies, FFmpeg and license file inputs. Find the installer and portable ZIP under `local_data/builds/v<version>`. For local validation, run the installer with `/extract "C:\path\to\new-folder"` to unpack without installing.

### Building the Mac app

Install the Xcode Command Line Tools (`xcode-select --install`), [uv](https://docs.astral.sh/uv/) and Node.js. From the repository root run

```bash
python3 apps/macos/build_studio.py
```

The script builds the React interface and downloads a standalone CPython 3.11 through uv. It installs the packages in `apps/macos/requirements.txt` into the bundle and adds a static FFmpeg build from the imageio-ffmpeg wheel. It then compiles the Swift window in `apps/macos/StudioApp.swift` for this Mac's architecture. The bundle runs `apps/entry.py`, the same engine entry point as the Windows app. It signs the bundle ad hoc and checks that the bundled interpreter can start the engine without your Python installation. The app and disk image are written to `local_data`.

To include **Find cars**, RF-DETR gap review and Apple GPU acceleration, download [Roboflow/rf-detr-small](https://huggingface.co/Roboflow/rf-detr-small) into `models/rf-detr-small`, export it with `python apps/export_onnx.py` in an environment with PyTorch, Transformers and ONNX Runtime, then rebuild. The export check uses random inputs. When two candidates have almost identical scores, their order can change. Without the model the app still tracks a car you select by hand. Use `--app-only` to skip the disk image, `--skip-web` to reuse `frontend/dist`, and `--gpl` to point to the GPLv3 text shipped with FFmpeg. Homebrew's FFmpeg copy is used by default when it is installed.
