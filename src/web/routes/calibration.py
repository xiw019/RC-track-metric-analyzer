from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response

from ...core.bird import FloorProjection, file_key, read_optional
from ...core.grid_detection import detect_grid, grid_attempts, grid_views
from ...core.seam_detection import detect_seams
from ...core.tile_fit import fit_tiles, inspect_tiles
from ...core.track_limits import detect_limits
from ..measurements import matrix_for
from ..schemas import (
    Calibration,
    OverheadLine,
    TimingLine,
)
from ..services import media
from ..services.overhead import recording_overhead
from ..services.calibration_edits import CalibrationEdits, SavedCalibration
from ..services.recording_store import RecordingStore
from .recordings import SETUP_HEADER, editor_recording, setup_header


def _calibration_response(response: Response, saved: SavedCalibration | None):
    if saved is None:
        return None
    response.headers[SETUP_HEADER] = saved.version
    return saved.calibration


def register_calibration(app: FastAPI, user, store: RecordingStore):
    selected = editor_recording(user, store)

    @app.post('/api/videos/{video_id}/calibration/inspect')
    def inspect_calibration(body: Calibration, recording=selected):
        path = recording.path
        meta = media.video_metadata(path)
        folder = recording.folder
        grid = read_optional(folder / 'floor.json') if body.use_grid else None
        if grid and grid.get('file') != file_key(path):
            grid = None
        marks = grid.get('intersections') if grid else body.tile_points
        reference = 0 if grid else body.reference
        if not marks or reference >= meta['frames']:
            raise HTTPException(422, 'Select a track grid or mark at least 12 tile corners.')
        try:
            inspection = inspect_tiles(
                marks,
                (meta['width'], meta['height']),
                reference,
                read_optional(folder / 'lens.json'),
                grid['shape'] if grid else None,
            )
            recording.verify_current()
            return inspection
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except (cv2.error, np.linalg.LinAlgError):
            raise HTTPException(422, 'Could not inspect the projection. Check the tile coordinates.')

    @app.post('/api/videos/{video_id}/calibration/detect')
    def detect_calibration(body: Calibration, recording=selected):
        path = recording.path
        meta = media.video_metadata(path)
        counts = (2 * body.width, 2 * body.height)
        if not all(n.is_integer() and 1 <= n <= 64 for n in counts):
            raise HTTPException(422, 'Use 1 to 64 whole tiles per side for automatic detection.')
        if body.reference >= meta['frames'] or any(
            not (0 <= x < meta['width'] and 0 <= y < meta['height']) for x, y in body.points
        ):
            raise HTTPException(422, 'Mark the four corners within a single video frame.')
        try:
            matrix_for(body)
            frame = media.read_frame(path, body.reference)
            points = detect_seams(frame, body.points, int(counts[0]), int(counts[1]))
            recording.verify_current()
            return {'points': points}
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except (cv2.error, np.linalg.LinAlgError):
            raise HTTPException(422, 'Could not detect tile seams. Try a larger rectangle.')

    def propose_grid(recording, reference, dotted, cancel):
        path = recording.path
        meta = media.video_metadata(path)
        if not 0 <= reference < meta['frames']:
            raise HTTPException(422, 'The calibration frame is outside the video range.')
        try:
            size = (meta['width'], meta['height'])
            lens = read_optional(recording.artifact('lens.json'))
            views = grid_views(path, reference, meta['frames'], cancel=cancel)
            for image, pattern in grid_attempts(views, dotted, cancel=cancel):
                try:
                    found = detect_grid(image, dotted=pattern, cancel=cancel)
                    if found is None:
                        continue
                    preview = inspect_tiles(found['tile_points'], size, reference, lens)
                except (ValueError, cv2.error, np.linalg.LinAlgError):
                    continue  # includes a singular fit: try the next image
                recording.verify_current()
                return {
                    'points': found['points'],
                    'width': found['cols'] / 2,
                    'height': found['rows'] / 2,
                    'reference': reference,
                    'tile_points': found['tile_points'],
                    'fit': preview['fit'],
                    'inspection': preview,
                }
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except (cv2.error, np.linalg.LinAlgError):
            pass
        if cancel.is_set():
            return Response(status_code=204)
        raise HTTPException(422, 'No reliable grid found. Mark four corners or try another frame.')

    @app.post('/api/videos/{video_id}/calibration/auto')
    async def auto_calibration(
        request: Request,
        reference: int = 0,
        dotted: bool | None = None,
        recording=selected,
    ):
        """Return a draft only. Stop the search when the driver switches to manual setup."""
        cancel = threading.Event()

        # This route has no body. Wait for the disconnect through the middleware
        # while OpenCV works, since an immediate poll can miss a queued event.
        async def watch_connection():
            # A receive can complete during cancellation. Another read may
            # wait for the response that is waiting for this watcher to exit.
            while not cancel.is_set():
                message = await request.receive()
                if message['type'] == 'http.disconnect':
                    cancel.set()
                    return

        watcher = asyncio.create_task(watch_connection())
        try:
            return await asyncio.to_thread(propose_grid, recording, reference, dotted, cancel)
        finally:
            cancel.set()
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

    @app.put('/api/videos/{video_id}/timing')
    def save_timing(body: TimingLine, response: Response, recording=selected,
                    version: str | None = setup_header):
        body.validate_line(media.video_metadata(recording.path))
        with store.lock:
            recording.verify_current()
            recording.verify_setup(version)
            if recording.calibration():
                raise HTTPException(409, 'Edit the finish line in the saved calibration.')
            store.atomic_json(recording.artifact('timing.json'), body.model_dump())
            response.headers[SETUP_HEADER] = recording.setup_version()
        return body

    def suggest_limits(plane):
        try:
            return detect_limits(media.read_frame(plane.video, plane.reference), plane)
        except (ValueError, OSError, HTTPException, cv2.error, np.linalg.LinAlgError):
            return None

    def project_limits(video, folder, body):
        try:
            return suggest_limits(FloorProjection(video, folder, body, matrix_for(body)))
        except (ValueError, OSError, cv2.error, np.linalg.LinAlgError):
            return None

    edits = CalibrationEdits(store, project_limits)

    @app.put('/api/videos/{video_id}/calibration')
    def save_calibration(body: Calibration, response: Response, auto_limits: bool = False,
                         recording=selected, version: str | None = setup_header):
        meta = media.video_metadata(recording.path)
        body.validate_line(meta)
        if body.reference >= meta['frames']:
            raise HTTPException(422, 'The calibration frame is outside the video range.')
        if any(not (0 <= x < meta['width'] and 0 <= y < meta['height']) for x, y in body.points):
            raise HTTPException(422, 'Points must be inside the video.')
        try:
            matrix_for(body)
            if body.tile_points is not None:
                if body.use_grid:
                    raise ValueError('Turn off the preset grid to use custom tile points.')
                tile, width, height = np.asarray(body.tile_points), 2 * body.width, 2 * body.height
                if not np.allclose(tile[:4, :2], body.points, atol=0.01) or not np.allclose(
                    tile[:4, 2:], [[0, 0], [width, 0], [width, height], [0, height]]
                ):
                    raise ValueError('The first four points must match the selected tile rectangle.')
                # Fit against the reviewed lens. Recheck again when committing the fit.
                with store.lock:
                    version = recording.verify_setup(version)
                    lens = read_optional(recording.folder / 'lens.json')
                fit_tiles(body.tile_points, (meta['width'], meta['height']), lens)
        except cv2.error as exc:
            raise HTTPException(422, 'Could not fit these seams. Check the marked points.') from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        saved = edits.save(recording, body, version, auto_limits=auto_limits)
        return _calibration_response(response, saved)

    @app.post('/api/videos/{video_id}/calibration/backfill-limits')
    async def backfill_limits(body: Calibration, response: Response, recording=selected,
                              version: str | None = setup_header):
        outcome = await asyncio.to_thread(edits.backfill, recording, body, version)
        if not isinstance(outcome, Future):
            return _calibration_response(response, outcome)
        # Each request may run on a different loop. A disconnect must leave
        # the shared worker and the other requests alive, even on failure.
        local = asyncio.wrap_future(outcome)
        try:
            return _calibration_response(response, await asyncio.shield(local))
        except asyncio.CancelledError:
            local.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            raise

    @app.put('/api/videos/{video_id}/calibration/finish')
    def overhead_finish(body: OverheadLine, response: Response, recording=selected,
                        version: str | None = setup_header):
        path = recording.path
        if len(body.finish) not in (0, 2) or any(abs(n) > 1e5 for p in body.finish for n in p):
            raise HTTPException(422, 'Select two endpoints on the track or clear the line.')
        folder = recording.folder
        with store.lock:
            recording.verify_setup(version)
            cal = recording.calibration()
            if not cal:
                raise HTTPException(422, 'Calibrate the track first.')
            try:
                plane = FloorProjection(path, folder, cal, matrix_for(cal))
                if plane.plane_key != body.plane_key:
                    raise HTTPException(409, 'Calibration changed. Reopen the overhead view.')
                line = TimingLine(
                    finish=plane.reference_pixels(body.finish), finish_reference=plane.reference
                )
                line.validate_line(media.video_metadata(path))
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except (cv2.error, np.linalg.LinAlgError):
                raise HTTPException(422, 'Could not map the line. Try the camera view.')
            cal.finish, cal.finish_reference = line.finish, line.finish_reference
            recording.verify_current()
            store.atomic_json(folder / 'calibration.json', cal.model_dump())
            response.headers[SETUP_HEADER] = recording.setup_version()
        return cal

    @app.get('/api/videos/{video_id}/overhead')
    @app.get('/api/videos/{video_id}/limits')
    def limits_preview(response: Response, detect: bool = False, recording=selected,
                       version: str | None = setup_header):
        preview = recording_overhead(store, recording, version, suggest_limits if detect else None)
        response.headers[SETUP_HEADER] = version
        return preview
