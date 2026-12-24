from __future__ import annotations

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse

from ..schemas import CarName
from ..services.recording_store import RecordingStore, ReportSource
from ..services.result_service import ResultService
from ..services.tracking_jobs import TrackingJobs
from .recordings import SETUP_HEADER, TRACKS_HEADER, edit_version, editor_recording, recording_info, setup_header


def _versioned(headers, snapshot):
    body, versions = snapshot
    headers[TRACKS_HEADER] = versions.tracks
    headers[SETUP_HEADER] = versions.setup
    headers['Cache-Control'] = 'no-store'
    return body


def report_body(service: ResultService, source: ReportSource, headers,
                expected_setup: str | None = None, expected_tracks: str | None = None) -> bytes:
    """Read one validated snapshot for the editor, offline report and exports."""
    return _versioned(headers, service.read(source, expected_setup, expected_tracks))


def register_results(app: FastAPI, user, store: RecordingStore, queue: TrackingJobs, service: ResultService):
    current_user = Depends(user)
    selected = editor_recording(user, store)

    saved = '/api/activities/{session_id}/runs/{run_id}/sources/{link_id}'
    tracks_header = Header(None, alias=TRACKS_HEADER)

    @app.get(saved + '/summary')
    def summary(session_id: str, run_id: str, link_id: str, response: Response, username=current_user,
                setup: str | None = setup_header, tracks: str | None = tracks_header):
        source = store.report_source(username, session_id, run_id, link_id)
        return _versioned(response.headers, service.summary(source, setup, tracks))

    @app.get(saved + '/laps/{track}/{number}')
    def lap(session_id: str, run_id: str, link_id: str, track: int, number: int, response: Response,
            username=current_user, setup: str | None = setup_header, tracks: str | None = tracks_header):
        source = store.report_source(username, session_id, run_id, link_id)
        return _versioned(response.headers, service.lap_samples(source, track, number, setup, tracks))

    @app.get(saved + '/report')
    def saved_report(session_id: str, run_id: str, link_id: str, response: Response, username=current_user,
                     setup: str | None = setup_header, tracks: str | None = Header(None, alias=TRACKS_HEADER)):
        source = store.report_source(username, session_id, run_id, link_id)
        try:
            body = report_body(service, source, response.headers, setup, tracks)
            return Response(body, media_type='application/json', headers=response.headers)
        except ValueError as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc

    @app.get('/api/videos/{video_id}/editor')
    def editor(response: Response, recording=editor_recording(user, store, require_source=True)):
        headers = response.headers
        video = recording_info(store, recording, headers)
        if video['tracked']:
            result = report_body(service, recording, headers, headers[SETUP_HEADER])
        else:
            headers[TRACKS_HEADER] = 'none'
            result = b'null'
        # Keep the validated report bytes intact, including on warm reads.
        body = b''.join((b'{"video":', JSONResponse(video).body, b',"result":', result, b'}'))
        return Response(body, media_type='application/json', headers=headers)

    @app.get('/api/videos/{video_id}/results')
    def results(response: Response, recording=selected, setup: str | None = setup_header,
                tracks: str | None = Header(None, alias=TRACKS_HEADER)):
        body = report_body(service, recording, response.headers, setup, tracks)
        return Response(body, media_type='application/json', headers=response.headers)

    @app.patch('/api/videos/{video_id}/cars/{car_id}')
    def rename_car(car_id: int, body: CarName, response: Response, recording=selected,
                   version: str | None = Header(None, alias=TRACKS_HEADER)):
        with queue.idle_recording(recording.owner, recording.video_id, 'Wait for tracking to finish before renaming a car.'):
            expected = edit_version(version)
            saved = recording.read_tracks(expected=expected)
            if not saved:
                raise HTTPException(404, 'Track the recording first.')
            car = next((c for c in saved['cars'] if c['id'] == car_id), None)
            if car is None:
                raise HTTPException(404, 'This car is no longer in the saved results.')
            car['name'] = body.name
            recording.verify_current()
            path = recording.names_path(expected.partition(':')[0])
            store.atomic_json(path, {str(c['id']): c['name'] for c in saved['cars'] if c.get('name')})
            response.headers[TRACKS_HEADER] = recording.tracks_version()
            return {'id': car_id, 'name': body.name}
