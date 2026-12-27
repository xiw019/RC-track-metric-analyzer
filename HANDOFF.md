# RC Track Studio engineering handoff

## Current state

`main` contains the application that was rebuilt from `94622bc`. macOS 0.6.1 is the current release, tagged `v0.6.1-macos`. Windows 0.6.0, tagged `v0.6.0`, is the current Windows release. It was built from `3f1fe11` on a Windows computer, so it lacks the changes of 0.6.1. Version 0.6.0 added the full Live values, the distance comparison for Live and recorded laps, faster recognition and the check for false floor scales. It uses `run-library-v9.sqlite3`, so it does not read a 0.5.0 library. Version 0.6.1 keeps that library and stops offering objects above the horizon as cars. The branch `feature/multi-car-analysis` adds braking marks on the racing line, stops the progress bar from moving back and keeps the map, G and lap comparison when one car or lap is incomplete. It is not released.

Read these first:

* [Target ownership](docs/Architecture.md#system-rebuild-from-94622bc) for who owns each value.
* [Register R53 to R87](docs/ProjectChecklist.md#system-rebuild-from-94622bc) for what changed and what is open.
* [Evidence](docs/ReviewVerification.md) for the measurements behind each decision.
* [Agent responsibilities](AGENTS.md), [Development](docs/Development.md) and [Releasing](RELEASING.md).

The history of earlier builds and research stages is in Git. See `git show f9072d8:HANDOFF.md`.

## How the system works

1. A recording and a Live camera feed the same modules. They differ in the input, in when the analysis runs and in how it ends.
2. The server computes laps and metrics once, stores them, and is the only source of these values. The client loads them. [metrics.py](src/analysis/metrics.py) and [timing.py](src/analysis/timing.py) hold the only definitions.
3. One SQLite library in the data folder holds Sessions, Runs, setups, analyses, laps, tracks and vehicles. The [schema](src/web/services/catalogue_schema.py) has no migrations. A schema change takes a new file name.
4. Samples of a recording are one immutable file per analysis. Inserting the analysis row publishes it.
5. Every edit names the version that the driver saw. A conflict asks the driver to reopen. No background process merges edits.

## Rules that are easy to break

* A car that was lost for more than 0.4 s has no lap time for that span.
* Opening a Run never starts detection or tracking and never writes.
* Track limits change only with the floor projection, a new lens or an explicit edit.
* An unconfirmed visual match never becomes a durable vehicle link.
* Windows narrower than 720 px are not supported. A phone is a camera, not a client.
* Keep recordings, model weights, libraries and credentials out of Git.

## Open work

* Live can still take a car with the same paint for the car that was lost up to two seconds before. See the [measured rate](docs/ReviewVerification.md#recorded-laps-on-the-rebuilt-system). With several cars on the track, a hidden car can still start a second Stint.
* The search for dotted mats takes 3 to 5 s on one frame. Live uses it when two frames show no seams.
* A video that was cropped by more than about 10% on one side can fail automatic recognition, because the check for false scales expects the camera centre near the middle of the picture. The driver must then mark the track. See [the limits](docs/ReviewVerification.md#false-floor-scales-and-lap-length).
* The floor scales of two recognitions of one track can differ by 1 to 3%. Lap length and distance differ by the same share. Lap times do not depend on the scale.
* Not tested on this branch: a physical camera, the Windows package, a CUDA device and a real recording of several cars. The Windows test suite passes in CI, and the engine of the Mac bundle passes on real clips.
* Detection accuracy, tracking algorithms, ReID and model training are paused.

## Verification checklist

1. While editing, run `python dev.py changed`. Inspect `--plan` when the scope is unclear.
2. Before integration, run the full Python suite, `npm test`, the client build and the three Chrome fixtures in [Development](docs/Development.md).
3. After a change to tracking, timing or projection, compare laps on the local recordings with the table in [Evidence](docs/ReviewVerification.md#recorded-laps-on-the-rebuilt-system).
4. Before a release, follow the [release checks](RELEASING.md#release-verification).

Merging to `main`, publishing a release and replacing an installed version each need explicit approval.
