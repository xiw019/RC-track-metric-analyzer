from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future
from dataclasses import dataclass

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response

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
from ..services.overhead import overhead
from ..services.recording_store import RecordingStore


@dataclass
class _Detection:
    snapshot: Calibration
    inputs: list
    # Only background checks can be joined. An explicit save owns its response.
    followers: Future[Calibration | None] | None


def _limits_for_save(old: Calibration | None, body: Calibration, auto_limits: bool):
    """Return the outline and checked flag, or None when detection is needed."""
    fields = ('points', 'width', 'height', 'reference', 'tile_points', 'use_grid')
    same = old is not None and all(getattr(old, field) == getattr(body, field) for field in fields)
    if not auto_limits or body.drive_mask:
        if old and not same and old.drive_mask and body.drive_mask == old.drive_mask:
            # An outline from another projection no longer fits.
            return None, False
        return body.drive_mask, body.limits_checked if auto_limits else True
    if same and (old.limits_checked or old.drive_mask):
        return old.drive_mask, True
    return None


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
            # A receive can complete during cancellation. Another read may
            # wait for the response that is waiting for this watcher to exit.
            while not cancel.is_set():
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
        return persist_calibration(username, video_id, body, auto_limits=auto_limits)

    @app.post('/api/videos/{video_id}/calibration/backfill-limits')
    async def backfill_limits(video_id: str, body: Calibration, username=current_user):
        outcome = await asyncio.to_thread(
            persist_calibration, username, video_id, body, auto_limits=True, backfill=True
        )
        if not isinstance(outcome, Future):
            return outcome
        # Each request may run on a different loop. A disconnect must leave
        # the shared worker and the other requests alive, even on failure.
        local = asyncio.wrap_future(outcome)
        try:
            return await asyncio.shield(local)
        except asyncio.CancelledError:
            local.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            raise

    detecting: dict[tuple[str, str], _Detection] = {}

    def persist_calibration(username, video_id, body, *, auto_limits, backfill=False):
        key = (username, video_id)
        video = store.video(username, video_id)
        path = store.artifact(username, video_id, 'calibration.json')
        folder = path.parent

        def inputs():
            files = [video, folder / 'lens.json']
            if body.use_grid:
                files.append(folder / 'floor.json')
            return [file_key(p) if p.is_file() else None for p in files]

        def write(mask, checked):
            updated = body.model_copy(update={'drive_mask': mask, 'limits_checked': checked})
            store.atomic_json(path, updated.model_dump())
            return updated

        with store.lock:
            old = store.calibration(username, video_id)
            if backfill:
                # The client identifies a saved snapshot. Never apply its edits.
                if old is None or old != body or old.limits_checked or old.drive_mask:
                    return None
                body = old
                pending = detecting.get(key)
                if pending is not None:
                    if pending.snapshot != old or pending.inputs != inputs():
                        return None
                    return pending.followers
            else:
                limits = _limits_for_save(old, body, auto_limits)
                if limits is not None:
                    updated = write(*limits)
                    detecting.pop(key, None)
                    return updated

            check = detecting[key] = _Detection(body, inputs(), Future() if backfill else None)

        # The detector runs outside the lock. Only its worker publishes the
        # outcome and removes the entry, regardless of the first client's lifetime.
        try:
            suggestion = project_limits(video, folder, body)
            with store.lock:
                current = (detecting.get(key) is check
                           and store.calibration(username, video_id) == old
                           and inputs() == check.inputs)
                if not current and not backfill:
                    raise HTTPException(409, 'The recording changed. Reopen it before saving.')
                result = write(suggestion, True) if current else None
        except BaseException as exc:
            if check.followers is not None:
                check.followers.set_exception(exc)
            raise
        else:
            if check.followers is not None:
                check.followers.set_result(result)
            return result
        finally:
            with store.lock:
                if detecting.get(key) is check:
                    del detecting[key]

    def project_limits(video, folder, body):
        try:
            return suggest_limits(FloorProjection(video, folder, body, matrix_for(body)))
        except (ValueError, OSError, cv2.error, np.linalg.LinAlgError):
            return None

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
        return overhead(store, username, video_id, suggest_limits if detect else None)
