# Build and test Studio

Routine account logins are read-only. Registration and first-login credential upgrades reserve users.json.tmp beside users.json. If a write is interrupted, stop account writers and inspect both files before moving aside a stale temporary file. Preserve the original credentials.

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

Run `python dev.py changed` while editing. Aim for feedback within 30 seconds on a configured machine. Coverage takes priority when a change involves a slow suite. The runner never truncates tests to meet the target.

1. **L1 · Quick**. Run `python dev.py quick` for domain, service, version and Run API smoke checks alongside all Node tests. This skips the production build and Chrome.
2. **L2 · Incremental**. Run `python dev.py changed` to select checks from the current Git changes. Python and frontend work run concurrently when both apply.
3. **L3 · Integration**. Run `python dev.py check` before integration. It discovers the entire Python suite, runs all Node tests and builds the production frontend with TypeScript.
4. **L4 · Release**. Run `python dev.py release` on the exact release source. It includes L3 and then the replay, activity and Session dashboard Chrome exercises using the build from that invocation. Complete the [private recording and platform checklist](../RELEASING.md#release-verification) separately. The command uses disposable libraries and leaves packaging, publication and installation to the release process.

### Inspect the selection

```powershell
python dev.py changed --plan
python dev.py changed --base origin/main --plan
python dev.py changed --base origin/main
```

The default comparison covers staged edits, unstaged edits and untracked files that Git does not ignore. It checks both paths of a rename and runs against files on disk. When edits overlap in the index and working tree, it checks the union of their paths. A clean tree selects L1. Markdown edits in the repository root and in `docs` also select L1 when they are the only changes, except for the illustrated practice guide. Use `--base origin/main` after committing to include branch changes since the common ancestor. Fetch the intended reference first. An invalid reference or unresolved conflict stops selection.

Use `--plan` with any level to see the proposed checks without installing dependencies or running tests. A plan alone provides no test evidence. Review the [selection rules](../qa_plan.py) and [their tests](../tests/test_qa_plan.py) when adding modules.

* A frontend edit runs every Node test, TypeScript and the production build. The illustrated practice guide and shared desktop steps have their own tests. Browser fixture and browser script edits also run Chrome.
* A change to the Session model selects the activity, activity API and track library suites. A mixed change combines tests without repeating modules. Editing a Python test selects that file. Deleting one triggers full discovery.
* Broad or unknown paths including `dev.py`, `qa_plan.py` and shared API schemas expand to L3. Changes to the frontend package manifest or lock also run Chrome. Run `npm ci --prefix frontend` after a lock change.
* Selection uses paths. It cannot infer every dependency. Include the affected integration exercises before merging changes to shared state, the workbench or browser behavior. Never substitute a quick pass for release evidence.

### Local timing reference

On the Windows development machine the 0.4.9 Python baseline took 100.6 seconds. Grid detection used 45.8 seconds, the Studio API used 30.9 and the activity API used 12.0. A quick run took 3.1 seconds with dependencies installed.

The following measurements used temporary Git changes to select real test suites against the same working tree. Each row is one local sample. No previous test result was reused.

| Change | Seconds |
| --- | ---: |
| Measurements | 2.52 |
| Vehicle tracking | 4.25 |
| Studio frontend | 8.55 |
| Session workspace service | 13.05 |
| Session model and frontend together | 14.59 |
| Tracking queue | 19.88 |

Grid detection, broad API changes, dependency installation and full verification can take longer than 30 seconds. Record the selected modules and elapsed time when investigating a slow check.

### Practice storage checks

For a change to live storage, use `python dev.py changed`. The storage tests cover atomic journal setup, repeated preparation, rollback, history batching, concurrent reading and recovery of a SQLite snapshot. They need no recording. The larger benchmark runs separately to keep the daily loop short.

Run `python tests/standings_benchmark.py` for the [standings comparison](ReviewVerification.md#session-scale). Use the same harness in both checkouts. It creates a new temporary owner for each size and reports statement counts separately from warmed read times. Keep the browser and other benchmark suites idle when comparing elapsed time.

Run `python tests/practice_benchmark.py` from the project root using the Python environment with the engine dependencies installed. The [benchmark](../tests/practice_benchmark.py) creates temporary catalogues for two and six cars, each with ten hours of synthetic timestamps. Allow several GB of free space in the temporary directory. It copies only test databases and verifies historical samples, identities, corrections and laps after two recovery passes. Read the [measurement notes](IdentityStorage.md#historical-storage-verification) before interpreting timings. The benchmark never opens the installed library.

### Capture under storage pressure

Run `python tests/practice_pressure.py path/to/video.mp4 path/to/marks.json --at 15` on a local recording with visible traffic. Supply a JSON object with `area` (a polygon of pixel pairs) and `finish` (two pixel pairs) in the 1280 × 720 receiver image. Choose a time after the first committed positions and before the last batch. Keep recordings, marks and reports outside Git.

The [probe](../tests/practice_pressure.py) creates three temporary libraries. Each pass runs FFmpeg at source pace through the normal receiver, automatic timing and continuous MP4 writer. Just before the first batch at or beyond the chosen time it drains prior writes and hashes the checkpoint. The second and third passes hold a competing SQLite write lock for 1.5 and 4.5 seconds respectively. Allow temporary disk space for a full recording. No camera, network listener or installed library is needed.

Each successful pass prints one JSON line. Require all three and a zero exit status. Compare the input clock digest, measurement digest and decoded frame counts across the first two passes. The last pass must fail a write, reopen as interrupted and match the first pass at the checkpoint. A partial clip is expected there. Read the [limits of these measurements](IdentityStorage.md#capture-under-storage-pressure) before interpreting the results. Run `python -m unittest discover -s tests -p "test_*pressure*.py"` for the synthetic controls.

For a database size limit, add \`--full\` to the same replay command. It uses two disposable libraries and emits the clean control first, then the interrupted trial with \`sqlite_error\` set to \`SQLITE_FULL\`. The writer connection cannot allocate new pages once the selected batch starts. SQLite can still use room in existing pages. The probe records the number of successfully committed batches and checks the same boundary in a fresh unrestricted replay. Choose an earlier time if the remaining writes fit. This exercises SQLite allocation failure without filling the drive or constraining the video directory.

### Focused commands

| Command | What it runs |
| --- | --- |
| `python dev.py web` | Frontend tests, TypeScript and a production build |
| `python dev.py browser` | Production build and three Chrome exercises in isolated libraries |
| `python dev.py tracking` | Car search, identity, tracking and recovery |
| `python dev.py grid` | Tile detection, lens and calibration |
| `python dev.py metrics` | Projection, lap timing and telemetry |
| `python dev.py api` | Video API, activity model, service boundaries, publication, track library and export contracts |
| `python dev.py windows` | Packaging, upgrade and version checks |
| `python dev.py engine` | Full Python suite |
| `python dev.py pack` | Local Windows installer in `local_data/preview-build/` |

Use focused checks while editing. GitHub Actions runs the relevant checks on pushes and pull requests. Interface changes run on Linux. Engine, desktop and test changes run on Windows. Each workflow also has a manual trigger. New work cancels older runs for the same branch or pull request. The workflows have read access only. They never publish a release or upload footage, weights or installers.

Run `python dev.py browser` for browser coverage alone. The release command already includes both exercises. Install Google Chrome on the test machine. The runner builds the interface before opening temporary libraries on private loopback ports. A generated oval recording provides two laps with different speeds. The first exercise checks playback, language persistence, units, telemetry and reopening a measured Run. The second covers the [activity workspace](ActivityWorkspace.md), including both drop targets, tracking, shared video links and a pinned layout revision. Neither needs a model or a personal recording. The frontend workflow also runs this command on Linux.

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

Both servers listen on localhost. Account mode uses `data/users.json` and each account's video library. Create an account with `python -c "from src.auth import UserManager; print(UserManager('data/users.json').register('name', 'password'))"`. After a successful rerun Studio keeps the prior result as `previous.json`.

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
python -I -B apps/windows/build_studio.py --skip-runtime
```

Setup verifies the optional NVIDIA pack against the published v0.3.0 part sizes and SHA-256 values in `Setup.cs`. No local GPU archive is needed to build Studio. Use `apps/windows/package_ai.py` only when preparing a new pack. Update the pack version, sizes and digests together.

The final build stages ONNX automatically. The script reads the pinned Microsoft.Web.WebView2 1.0.4402.50 NuGet package from Downloads or `--sdk`, and uses the .NET Framework C# compiler. See `apps/windows/package_runtime.py` for native dependencies, FFmpeg and license file inputs. Find the installer and portable ZIP under `local_data/builds/v<version>`. For local validation, run the installer with `/extract "C:\path\to\new-folder"` to unpack without installing.

### Building the Mac app

Install the Xcode Command Line Tools (`xcode-select --install`), [uv](https://docs.astral.sh/uv/) and Node.js. From the repository root run

```bash
python3 apps/macos/build_studio.py
```

The script builds the React interface and downloads a standalone CPython 3.11 through uv. It installs the packages in `apps/macos/requirements.txt` into the bundle and adds a static FFmpeg build from the imageio-ffmpeg wheel. It then compiles the Swift window in `apps/macos/StudioApp.swift` for this Mac's architecture. The bundle runs `apps/entry.py`, the same engine entry point as the Windows app. It signs the bundle ad hoc and checks that the bundled interpreter can start the engine without your Python installation. The app and disk image are written to `local_data`.

To include **Find cars**, RF-DETR gap review and Apple GPU acceleration, download [Roboflow/rf-detr-small](https://huggingface.co/Roboflow/rf-detr-small) into `models/rf-detr-small`, export it with `python apps/export_onnx.py` in an environment with PyTorch, Transformers and ONNX Runtime, then rebuild. The export check uses random inputs. When two candidates have almost identical scores, their order can change. Without the model the app still tracks a car you select by hand. Use `--app-only` to skip the disk image, `--skip-web` to reuse `frontend/dist`, and `--gpl` to point to the GPLv3 text shipped with FFmpeg. Homebrew's FFmpeg copy is used by default when it is installed.
