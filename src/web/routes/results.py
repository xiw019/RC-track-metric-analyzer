from __future__ import annotations

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse

from ..schemas import CarName
from ..services.recording_store import Recording, RecordingStore, ReportSource, TracksChanged
from ..services.report_cache import ReportCache, revision
from ..services.result_service import ResultService
from ..services.tracking_jobs import TrackingJobs
from .recordings import TRACKS_HEADER, edit_version, editor_recording


def register_results(app: FastAPI, user, store: RecordingStore, queue: TrackingJobs, service: ResultService):
    current_user = Depends(user)
    selected = editor_recording(user, store)
    cache = ReportCache()

    def report_response(source: ReportSource, headers=None):
        # Use the same short file guard as car edits and track publication.
        with store.lock:
            before = revision(source)
            version = None
            if isinstance(source, Recording) and source.source:
                version = before.tracks if before else source.tracks_version()
                headers[TRACKS_HEADER] = version
        body = cache.get(source, before) if before else None
        if body is not None:
            source.verify_current()
            return Response(body, media_type='application/json', headers=headers)

        if isinstance(source, Recording):
            report, products = service.measure(source, expected=version)
        else:
            report, products = service.saved_report(source), None
        response = JSONResponse(report, headers=headers)
        with store.lock:
            after = revision(source) if before else None
            if version is not None and (after.tracks if after else source.tracks_version()) != version:
                raise TracksChanged()
            cache.remember(source, before, after, products, report, response.body)
        return response

    @app.get('/api/activities/{session_id}/runs/{run_id}/sources/{link_id}/report')
    def saved_report(session_id: str, run_id: str, link_id: str, username=current_user):
        source = store.report_source(username, session_id, run_id, link_id)
        try:
            return report_response(source)
        except ValueError as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc

    @app.get('/api/videos/{video_id}/results')
    def results(response: Response, recording=selected):
        return report_response(recording, response.headers)

    @app.patch('/api/videos/{video_id}/cars/{car_id}')
    def rename_car(car_id: int, body: CarName, response: Response, recording=selected,
                   version: str | None = Header(None, alias=TRACKS_HEADER)):
        with queue.idle_recording(recording.owner, recording.video_id, 'Wait for tracking to finish before renaming a car.'):
            expected = edit_version(recording, version)
            saved = recording.read_tracks(expected=expected)
            if not saved:
                raise HTTPException(404, 'Track the recording first.')
            car = next((c for c in saved['cars'] if c['id'] == car_id), None)
            if car is None:
                raise HTTPException(404, 'This car is no longer in the saved results.')
            car['name'] = body.name
            recording.verify_current()
            store.atomic_json(recording.tracks_path, saved)
            response.headers[TRACKS_HEADER] = recording.tracks_version()
            return {'id': car_id, 'name': body.name}
