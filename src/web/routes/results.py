from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from ..schemas import CarName
from ..services.recording_store import RecordingStore
from ..services.result_service import ResultService
from ..services.tracking_jobs import TrackingJobs


def register_results(app: FastAPI, user, store: RecordingStore, queue: TrackingJobs, service: ResultService):
    current_user = Depends(user)

    @app.get('/api/activities/{session_id}/runs/{run_id}/sources/{link_id}/report')
    def saved_report(session_id: str, run_id: str, link_id: str, username=current_user):
        report = service.saved_report(username, session_id, run_id, link_id)
        try:
            return JSONResponse(report)
        except ValueError as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc

    @app.get('/api/videos/{video_id}/results')
    def results(video_id: str, username=current_user):
        return JSONResponse(service.result_for(username, video_id).payload)

    @app.patch('/api/videos/{video_id}/cars/{car_id}')
    def rename_car(video_id: str, car_id: int, body: CarName, username=current_user):
        with queue.idle_recording(username, video_id, 'Wait for tracking to finish before renaming a car.'):
            recording = store.recording(username, video_id)
            saved = recording.read_tracks()
            if not saved:
                raise HTTPException(404, 'Track the recording first.')
            car = next((c for c in saved['cars'] if c['id'] == car_id), None)
            if car is None:
                raise HTTPException(404, 'This car is no longer in the saved results.')
            car['name'] = body.name
            recording.verify_current()
            store.atomic_json(recording.tracks_path, saved)
            return {'id': car_id, 'name': body.name}
