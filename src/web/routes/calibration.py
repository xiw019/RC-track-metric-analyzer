from __future__ import annotations

import asyncio
import threading

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response

from ...core.bird import FloorProjection, TrackPlane, file_key, read_optional
from ...core.drivable import mask_origin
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
from ..services.recording_store import RecordingStore


def register_calibration(app: FastAPI, user, store: RecordingStore):
    current_user = Depends(user)

    @app.post('/api/videos/{video_id}/calibration/inspect')
    def inspect_calibration(video_id: str, body: Calibration, username=current_user):
        path = store.video(username, video_id)
        meta = media.video_metadata(path)
        folder = store.artifact(username, video_id, 'calibration.json').parent
        grid = read_optional(folder / 'floor.json') if body.use_grid else None
        if grid and grid.get('file') != file_key(path):
            grid = None
        marks = grid.get('intersections') if grid else body.tile_points
        reference = 0 if grid else body.reference
        if not marks or reference >= meta['frames']:
            raise HTTPException(422, 'Select a track grid or mark at least 12 tile corners.')
        try:
            return inspect_tiles(
                marks,
                (meta['width'], meta['height']),
                reference,
                read_optional(folder / 'lens.json'),
                grid['shape'] if grid else None,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except (cv2.error, np.linalg.LinAlgError):
            raise HTTPException(422, 'Could not inspect the projection. Check the tile coordinates.')

    @app.post('/api/videos/{video_id}/calibration/detect')
    def detect_calibration(video_id: str, body: Calibration, username=current_user):
        path = store.video(username, video_id)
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
            return {'points': detect_seams(frame, body.points, int(counts[0]), int(counts[1]))}
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except (cv2.error, np.linalg.LinAlgError):
            raise HTTPException(422, 'Could not detect tile seams. Try a larger rectangle.')

    def propose_grid(username, video_id, reference, dotted, cancel):
        path = store.video(username, video_id)
        meta = media.video_metadata(path)
        if not 0 <= reference < meta['frames']:
            raise HTTPException(422, 'The calibration frame is outside the video range.')
        try:
            size = (meta['width'], meta['height'])
            lens = read_optional(store.artifact(username, video_id, 'lens.json'))
            views = grid_views(path, reference, meta['frames'], cancel=cancel)
            for image, pattern in grid_attempts(views, dotted, cancel=cancel):
                try:
                    found = detect_grid(image, dotted=pattern, cancel=cancel)
                    if found is None:
                        continue
                    preview = inspect_tiles(found['tile_points'], size, reference, lens)
                except (ValueError, cv2.error, np.linalg.LinAlgError):
                    continue  # includes a singular fit: try the next image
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
        video_id: str,
        reference: int = 0,
        dotted: bool | None = None,
        username=current_user,
    ):
        """Return a draft only. Stop the search when the driver switches to manual setup."""
        cancel = threading.Event()

        # This route has no body. Wait for the disconnect through the middleware
        # while OpenCV works, since an immediate poll can miss a queued event.
        async def watch_connection():
            while True:
                message = await request.receive()
                if message['type'] == 'http.disconnect':
                    cancel.set()
                    return

        watcher = asyncio.create_task(watch_connection())
        try:
            return await asyncio.to_thread(propose_grid, username, video_id, reference, dotted, cancel)
        finally:
            cancel.set()
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

    @app.put('/api/videos/{video_id}/timing')
    def save_timing(video_id: str, body: TimingLine, username=current_user):
        body.validate_line(media.video_metadata(store.video(username, video_id)))
        with store.lock:
            if store.calibration(username, video_id):
                raise HTTPException(409, 'Edit the finish line in the saved calibration.')
            store.atomic_json(store.artifact(username, video_id, 'timing.json'), body.model_dump())
        return body

    def suggest_limits(plane):
        try:
            return detect_limits(media.read_frame(plane.video, plane.reference), plane)
        except (ValueError, OSError, HTTPException, cv2.error, np.linalg.LinAlgError):
            return None

    @app.put('/api/videos/{video_id}/calibration')
    def save_calibration(video_id: str, body: Calibration, auto_limits: bool = False, username=current_user):
        meta = media.video_metadata(store.video(username, video_id))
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
                fit_tiles(
                    body.tile_points,
                    (meta['width'], meta['height']),
                    read_optional(store.artifact(username, video_id, 'lens.json')),
                )
        except cv2.error as exc:
            raise HTTPException(422, 'Could not fit these seams. Check the marked points.') from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        folder = store.artifact(username, video_id, 'calibration.json').parent
        projection = ('points', 'width', 'height', 'reference', 'tile_points', 'use_grid')

        def settled(old):
            """Limits already detected, drawn or cleared for this projection."""
            return bool(old and (old.limits_checked or old.drive_mask)
                        and all(getattr(old, k) == getattr(body, k) for k in projection))

        if not auto_limits:
            # The track limits editor: an explicit outline, or an explicit clear.
            body.limits_checked = True
        suggestion = None
        detect = auto_limits and not body.drive_mask and not settled(store.calibration(username, video_id))
        if detect:
            try:
                plane = FloorProjection(store.video(username, video_id), folder, body, matrix_for(body))
                suggestion = suggest_limits(plane)
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError):
                pass  # Optional limits must never prevent a valid calibration.
        with store.lock:
            old = store.calibration(username, video_id)
            if auto_limits and not body.drive_mask:
                if settled(old):
                    body.drive_mask, body.limits_checked = old.drive_mask, True
                elif detect:
                    # Detected once, also for calibrations saved before detection existed.
                    body.drive_mask, body.limits_checked = suggestion, True
            if old and old.drive_mask and body.drive_mask == old.drive_mask:
                if any(getattr(old, k) != getattr(body, k) for k in projection):
                    # Limits drawn on another projection no longer fit. Detect again.
                    body.drive_mask, body.limits_checked = None, False
            store.atomic_json(store.artifact(username, video_id, 'calibration.json'), body.model_dump())
        return body

    @app.put('/api/videos/{video_id}/calibration/finish')
    def overhead_finish(video_id: str, body: OverheadLine, username=current_user):
        path = store.video(username, video_id)
        if len(body.finish) not in (0, 2) or any(abs(n) > 1e5 for p in body.finish for n in p):
            raise HTTPException(422, 'Select two endpoints on the track or clear the line.')
        folder = store.artifact(username, video_id, 'calibration.json').parent
        with store.lock:
            cal = store.calibration(username, video_id)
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
            store.atomic_json(folder / 'calibration.json', cal.model_dump())
        return cal

    @app.get('/api/videos/{video_id}/overhead')
    @app.get('/api/videos/{video_id}/limits')
    def limits_preview(video_id: str, detect: bool = False, username=current_user):
        cal = store.calibration(username, video_id)
        if not cal:
            raise HTTPException(422, 'Calibrate the track first.')
        try:
            with store.projection_lock:
                # Only the calibration image is needed to draw the track boundary.
                plane = TrackPlane(
                    store.video(username, video_id),
                    store.artifact(username, video_id, 'calibration.json').parent,
                    cal,
                    matrix_for(cal),
                    frame_range=(cal.reference, cal.reference),
                )
                suggestion = suggest_limits(plane) if detect else None
                boundary = list(cal.drive_mask.outer) if cal.drive_mask else []
                if suggestion:
                    boundary.extend(suggestion.outer)
                data = {'cars': []}
                plane.render(data, video_id, boundary=boundary)
                return dict(
                    data['bird'], maskOrigin=mask_origin(plane, data['bird']), suggestedLimits=suggestion
                )
        except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
            raise HTTPException(
                422, 'Check the track calibration before opening the overhead view.'
            ) from exc
