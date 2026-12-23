from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse

from ..schemas import CarName
from ..services.recording_store import RecordingStore
from ..services.result_service import ResultService
from ..services.tracking_jobs import TrackingJobs
from .recordings import editor_recording


def register_results(app: FastAPI, user, store: RecordingStore, queue: TrackingJobs, service: ResultService):
    current_user = Depends(user)
    selected = editor_recording(user, store)

    @app.get('/api/activities/{session_id}/runs/{run_id}/sources/{link_id}/report')
    def saved_report(session_id: str, run_id: str, link_id: str, username=current_user):
        report = service.saved_report(username, session_id, run_id, link_id)
        try:
            return JSONResponse(report)
        except ValueError as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc

    @app.get('/api/videos/{video_id}/results')
    def results(response: Response, recording=selected):
        return JSONResponse(service.measure(recording), headers=response.headers)

    @app.patch('/api/videos/{video_id}/cars/{car_id}')
    def rename_car(car_id: int, body: CarName, recording=selected):
        with queue.idle_recording(recording.owner, recording.video_id, 'Wait for tracking to finish before renaming a car.'):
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
