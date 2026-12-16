from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from ...core.bird import read_optional
from ..schemas import CarName
from ..services.recording_store import RecordingStore
from ..services.result_service import ResultService
from ..services.tracking_jobs import TrackingJobs


def register_results(app: FastAPI, user, store: RecordingStore, queue: TrackingJobs, service: ResultService):
    current_user = Depends(user)

    @app.get('/api/videos/{video_id}/results')
    def results(video_id: str, username=current_user):
        return JSONResponse(service.result_for(username, video_id))

    @app.patch('/api/videos/{video_id}/cars/{car_id}')
    def rename_car(video_id: str, car_id: int, body: CarName, username=current_user):
        path = store.artifact(username, video_id, 'tracks.json')
        with store.lock:
            if any(
                j['_user'] == username and j['video_id'] == video_id and j['status'] in ('queued', 'running')
                for j in queue.jobs.values()
            ):
                raise HTTPException(409, 'Wait for tracking to finish before renaming a car.')
            saved = read_optional(path)
            if not saved:
                raise HTTPException(404, 'Track the recording first.')
            car = next((c for c in saved['cars'] if c['id'] == car_id), None)
            if car is None:
                raise HTTPException(404, 'This car is no longer in the saved results.')
            car['name'] = body.name
            store.atomic_json(path, saved)
            return {'id': car_id, 'name': body.name}
