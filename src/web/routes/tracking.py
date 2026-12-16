from __future__ import annotations

import math
from typing import Literal

import cv2
from fastapi import Depends, FastAPI, HTTPException

from ...core.bird import read_optional
from ...core.refinement import find_cars
from ...core.rf_recovery import available
from ...core.rf_recovery.search import reference_frames
from ..schemas import (
    AnalysisOptions,
    TrackRequest,
)
from ..services import media
from ..services.recording_store import RecordingStore
from ..services.tracking_jobs import TrackingJobs, public_job


def register_tracking(app: FastAPI, user, store: RecordingStore, queue: TrackingJobs):
    current_user = Depends(user)

    @app.post('/api/videos/{video_id}/find')
    def suggest(
        video_id: str,
        frame: int,
        device: Literal['auto', 'cpu', 'cuda'] = 'auto',
        start_frame: int = 0,
        end_frame: int | None = None,
        username=current_user,
    ):
        path = store.video(username, video_id)
        if not available():
            raise HTTPException(422, 'RF-DETR is unavailable.')
        meta = media.video_metadata(path)
        last = meta['frames'] - 1 if end_frame is None else end_frame
        if not 0 <= start_frame <= frame < last < meta['frames']:
            raise HTTPException(422, 'Choose a frame before the end of the analysis range.')

        def locate():
            image = media.read_frame(path, frame)
            indices = reference_frames(frame, start_frame, last, meta['fps'])
            backgrounds = [cv2.cvtColor(media.read_frame(path, idx), cv2.COLOR_BGR2GRAY) for idx in indices]
            allowed = queue.tracking_guard(username, video_id, path, (frame, frame))
            return find_cars(
                image, backgrounds, device, (lambda point: allowed(point, frame)) if allowed else None
            )

        # Detection shares the model and worker with full-video tracking.
        with store.lock:
            if any(j['status'] in ('queued', 'running') for j in queue.jobs.values()):
                raise HTTPException(409, 'Finish the current tracking run first.')
            future = queue.executor.submit(locate)
        try:
            return future.result()
        except (RuntimeError, ImportError, ValueError, OSError, cv2.error) as exc:
            raise HTTPException(422, 'RF-DETR could not scan this frame. Try a manual box.') from exc

    @app.post('/api/videos/{video_id}/track')
    def track(video_id: str, body: TrackRequest, username=current_user):
        meta = media.video_metadata(store.video(username, video_id))
        if body.frame >= meta['frames'] - 1:
            raise HTTPException(
                422,
                'Choose an earlier frame and select the car again. Tracking needs at least two frames; the final frame cannot be a starting point.',
            )
        last = meta['frames'] - 1
        if body.keep_prefix:
            saved = read_optional(store.artifact(username, video_id, 'tracks.json'))
            if not saved or len(body.cars) != 1 or len(saved['cars']) != 1:
                raise HTTPException(422, 'Save a track for a single car before resuming.')
            first, last = media.tracked_range(saved)
            if not first < body.frame < last or body.end_frame not in (None, last):
                raise HTTPException(422, 'Resume within the saved range or start a new analysis.')
        if body.end_frame is None:
            body.end_frame = last
        if not body.frame < body.end_frame < meta['frames']:
            raise HTTPException(422, 'End on a frame after the start and within the recording.')
        if len({c.id for c in body.cars}) != len(body.cars):
            raise HTTPException(422, 'Car IDs must be unique.')
        centers = []
        for car in body.cars:
            x, y, w, h = car.bbox
            if w < 4 or h < 4 or x < 0 or y < 0 or x + w > meta['width'] or y + h > meta['height']:
                raise HTTPException(
                    422,
                    'Each selection box must fit inside the recording and be at least 4 pixels wide and high.',
                )
            center = (x + w / 2, y + h / 2)
            if any(math.dist(center, point) < 1 for point in centers):
                raise HTTPException(
                    422, 'Select each car only once. Choose a frame where the cars are separate.'
                )
            centers.append(center)
        return queue.enqueue(username, video_id, body)

    @app.post('/api/videos/{video_id}/recover')
    def detect_gaps(video_id: str, body: AnalysisOptions | None = None, username=current_user):
        if not store.artifact(username, video_id, 'tracks.json').exists():
            raise HTTPException(404, 'Track the recording first.')
        options = body or AnalysisOptions()
        if not options.rf_detr and not options.bidirectional:
            raise HTTPException(422, 'Enable RF-DETR or bidirectional tracking first.')
        return queue.enqueue(username, video_id, options)

    @app.get('/api/jobs')
    def active_jobs(username=current_user):
        return [
            public_job(j)
            for j in queue.jobs.values()
            if j['_user'] == username and j['status'] in ('queued', 'running')
        ]

    @app.get('/api/jobs/{jid}')
    def job_status(jid: str, username=current_user):
        return public_job(queue.find_job(jid, username))

    @app.post('/api/jobs/{jid}/cancel')
    def cancel_job(jid: str, username=current_user):
        with store.lock:
            job = queue.find_job(jid, username)
            job['_cancel'].set()
        return public_job(job)
