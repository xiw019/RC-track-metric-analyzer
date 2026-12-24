from __future__ import annotations

import math
from typing import Literal

import cv2
from fastapi import Depends, FastAPI, Header, HTTPException, Response

from ...core.refinement import find_cars
from ...core.rf_recovery import available
from ...core.rf_recovery.search import reference_frames
from ..schemas import (
    AnalysisOptions,
    TrackRequest,
)
from ..services import media
from ..services.recording_store import RecordingStore
from ..services.tracking_jobs import TrackingJobs
from .recordings import SETUP_HEADER, TRACKS_HEADER, edit_version, editor_recording, setup_header


def register_tracking(app: FastAPI, user, store: RecordingStore, queue: TrackingJobs):
    current_user = Depends(user)
    selected = editor_recording(user, store)

    @app.post('/api/videos/{video_id}/find')
    def suggest(
        response: Response,
        frame: int,
        device: Literal['auto', 'cpu', 'cuda'] = 'auto',
        start_frame: int | None = None,
        end_frame: int | None = None,
        recording=selected,
        setup: str | None = setup_header,
    ):
        if not available():
            raise HTTPException(422, 'RF-DETR is unavailable.')
        path, view, meta = recording.analysis_source(default_end=end_frame is None)
        first, limit = (view.first, view.last) if view else (0, meta['frames'] - 1)
        start = first if start_frame is None else start_frame
        last = limit if end_frame is None else end_frame
        if not first <= start <= frame < last <= limit:
            raise HTTPException(422, 'Choose a frame before the end of the analysis range.')

        def locate(allowed):
            image = media.read_frame(path, frame)
            indices = reference_frames(frame, start, last, meta['fps'])
            backgrounds = [cv2.cvtColor(media.read_frame(path, idx), cv2.COLOR_BGR2GRAY) for idx in indices]
            return find_cars(image, backgrounds, device, allowed)

        try:
            result = queue.detect_frame(recording, frame, setup, locate)
            if setup is not None:
                response.headers[SETUP_HEADER] = setup
            return result
        except (RuntimeError, ImportError, ValueError, OSError, cv2.error) as exc:
            raise HTTPException(422, 'RF-DETR could not scan this frame. Try a manual box.') from exc

    @app.post('/api/videos/{video_id}/track')
    def track(body: TrackRequest, recording=selected,
              version: str | None = Header(None, alias=TRACKS_HEADER), setup: str | None = setup_header):
        _, view, meta = recording.analysis_source(
            default_end=body.end_frame is None and not body.keep_prefix,
        )
        if body.frame >= meta['frames'] - 1:
            raise HTTPException(
                422,
                'Choose an earlier frame and select the car again. Tracking needs at least two frames; the final frame cannot be a starting point.',
            )
        last = view.last if view else meta['frames'] - 1
        if view and (body.frame < view.first or body.frame >= last or
                     (body.end_frame is not None and body.end_frame > last)):
            raise HTTPException(422, 'Keep tracking within the selected Run interval.')
        expected = edit_version(recording, version)
        if body.keep_prefix:
            saved = (recording.read_tracks(guard=store.lock, expected=expected)
                     if recording.tracks_path.is_file() else None)
            if not saved or len(body.cars) != 1 or len(saved['cars']) != 1:
                raise HTTPException(422, 'Save a track for a single car before resuming.')
            if body.cars[0].id != saved['cars'][0]['id']:
                raise HTTPException(422, 'Select the same car to resume tracking.')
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
        return queue.enqueue(recording, body, expected=expected, setup=setup)

    @app.post('/api/videos/{video_id}/recover')
    def detect_gaps(body: AnalysisOptions | None = None, recording=selected,
                    version: str | None = Header(None, alias=TRACKS_HEADER), setup: str | None = setup_header):
        if not recording.tracks_path.is_file():
            raise HTTPException(404, 'Track the recording first.')
        options = body or AnalysisOptions()
        if not options.rf_detr and not options.bidirectional:
            raise HTTPException(422, 'Enable RF-DETR or bidirectional tracking first.')
        return queue.enqueue(recording, options, expected=edit_version(recording, version), setup=setup)

    @app.get('/api/jobs')
    def active_jobs(username=current_user):
        return queue.active(username)

    @app.get('/api/videos/{video_id}/last-job')
    def last_job(response: Response, recording=selected):
        """An interrupted job has no confirmed publication and is never resubmitted automatically."""
        response.headers['Cache-Control'] = 'private, no-store'
        return queue.last(recording)

    @app.get('/api/jobs/{jid}')
    def job_status(jid: str, username=current_user):
        return queue.status(username, jid)

    @app.post('/api/jobs/{jid}/cancel')
    def cancel_job(jid: str, username=current_user):
        return queue.cancel(username, jid)
