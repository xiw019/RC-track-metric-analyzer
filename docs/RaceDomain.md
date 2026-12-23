# Race data and recorded analysis

**Terminology.** This guide describes one measured report. The [activity workspace](ActivityWorkspace.md) stores the visit and its Runs. See the [architecture guide](Architecture.md#identity-and-ownership) for the distinction between a measured Track, a published layout revision and the camera calibration.

[ResultService](../src/web/services/result_service.py) finishes measurement and projection before handing its result to [RecordedAnalysis](../src/analysis/recorded.py). Use `analysis.report` for lap and telemetry logic. Accessing it builds a [MeasuredReport](../src/domain/race.py) once for that result. There is no cache across requests.

The adapter borrows sample rows, distance channels and the reference path. Treat both the payload and these sequences as read only. Frozen data classes protect field assignment, while nested arrays remain shared. Each pass over vehicle telemetry produces fresh typed samples. Reading lap counts never walks the frames.

## Choosing a boundary

* Use a vehicle ID to select a car. Lap numbers belong to that vehicle. The adapter matches the existing positional key for legacy cars without IDs.
* A timed lap only needs a number and duration. Crossing times retain their original precision. Frame indices stay relative to the source recording. Missing geometry, measurements and distance channels remain absent. A candidate alone cannot supply a measured position.
* A source without video can construct domain values directly. It can omit frames, geometry and telemetry. Keep source specific diagnostics in the adapter.
* The [CSV writer](../src/analysis/trajectory_csv.py) reads original pixel coordinates and recovery fields. For ordered frames it assigns each lap from its first frame up to the next crossing, excluding the end frame. Frames outside completed laps keep empty timing cells. This convention applies to CSV. The measurement engine retains its own sampling rules.
* JSON responses and version 1 archives keep the original payload, including unfamiliar fields. A snapshot owns its image URL. Saving copies only the result and image dictionaries when changing that URL. Revision checks, source stamps and atomic publication stay with [saved sessions](../src/web/saved_sessions.py).

Opening an archive still reads stored JSON directly. To analyze the same data in Python, pass the snapshot ID separately. The recording ID continues to identify the source when present.

```python
from src.analysis.recorded import RecordedAnalysis

analysis = RecordedAnalysis(snapshot["result"], report_id=snapshot["metadata"]["id"])
for vehicle in analysis.report.vehicles:
    for lap in vehicle.laps:
        print(vehicle.id, lap.number, lap.duration_s)
```

For an open Studio report, `report.id` is the verified link ID and `report.recording_id` comes from `video.id` in the payload. An archived report uses the snapshot ID and retains its original source ID when present. Older results may have no source ID. Leave it absent. Resolve the owning visit and outing from the activity catalogue.

Existing scripts can still use `Session`, `recorded_session`, `session_id` and `analysis.session`. The old and new accessors return the same object. Supplying conflicting keys raises `ValueError`. See [the identity checks](ReviewVerification.md#report-identity).

## Regression procedure

Use the [verification levels](Development.md#choose-a-check) during development. Run `python dev.py release` for full automated coverage. The [model tests](../tests/test_race_domain.py) exercise missing data and source identity. The [contract tests](../tests/test_analysis_contract.py) pin response bytes, CSV escaping and timing, independent image URLs and archive behavior.

For a recording comparison, isolate each run in a fresh library. Copy the same videos and setup files. Use the original selection, frame range, tracking options and device. Compare the published track digest, full result bytes, lap times and both exports. In the legacy API tests, read an older ZIP with the original video absent and verify that the image and analysis still open. Keep all recordings and captures outside Git.

## Local validation on Windows

The comparison used application code from `3caea72`. Commit `6c2d88b` changed only a README link. The model and consumer patches were replayed on that base. The browser fixture now supplies a completed calibration, keeping the existing assertion that replay submits no writes. Without that flag the original branch also attempted an automatic calibration on startup. Legacy recordings were exercised separately.

The baseline passed 251 Python tests. The model stage passed 259 and the consumer stage passed 263. Each passed 89 frontend tests and the production build. Both stages also passed the two lap Chrome exercise with the corrected fixture.

The real CPU runs covered 0174 with 2362 rows and four laps, the white car with 4266 rows and thirteen laps, and Hong Kong 2023 with 1614 rows and two laps per car. Both stages matched all three original track digests, result bytes and CSV and JSON downloads. The 33 API paths and complete OpenAPI document matched the updated baseline. A version 1 archive opened without the recording or another measurement. Fresh snapshots matched after accounting for the generated ID, its image URL and creation time.

Chrome exercised playback, manual selection, automatic detection, queued cancellation, snapshot save and reopen, switching recordings and a simulated rejection. Both stages matched all 21 captures pixel for pixel and all 2412 telemetry values. Coverage included English and Chinese across four viewport sizes. Older recordings with an existing outline still submitted calibration requests on reload in the baseline. Windows also logged connection resets during preview teardown. Neither behavior was introduced by the model.

On the white car result, 30 alternating calls per CSV implementation gave medians of 28.43 ms before and 28.68 ms after. The source data was already in memory. Peak traced Python allocations during serialization increased by 4200 bytes. Building the cached session view peaked below 5 KB for both 4266 rows and a repeated input of 85320 rows. These measurements exclude the loaded payload, inference and native memory. They establish no speed improvement.

This pass used existing calibration data and isolated local libraries. It did not cover CUDA, macOS, native installers or prolonged use.

## Rollback

Revert the consumer change first. This restores the original routes and snapshot writer while keeping the domain and characterization tests available. Revert the model change next if needed. Neither step requires a data migration.
