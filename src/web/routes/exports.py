from __future__ import annotations

import json

from fastapi import FastAPI, Header, HTTPException, Response

from ...analysis.recorded import RecordedAnalysis
from ...analysis.trajectory_csv import trajectory_csv
from ..services.recording_store import SetupChanged, TracksChanged
from ..services.result_service import ResultService
from .recordings import TRACKS_HEADER, editor_recording, setup_header
from .results import report_body


def register_exports(app: FastAPI, user, service: ResultService):
    selected = editor_recording(user, service.store)

    @app.get('/api/videos/{video_id}/export/{format}')
    def export(format: str, response: Response, recording=selected, setup: str | None = setup_header,
               tracks: str | None = Header(None, alias=TRACKS_HEADER)):
        if format not in ('json', 'csv'):
            raise HTTPException(404, 'Unknown format.')
        headers = response.headers
        # A direct download without a selection reads the current report. An
        # editor download must bind both versions and the complete selection.
        if 'X-RC-Source' in headers:
            if not setup:
                raise SetupChanged()
            if not tracks:
                raise TracksChanged()
        elif setup is not None or tracks is not None:
            raise HTTPException(404, 'Run source unavailable.')
        body = report_body(service, recording, headers, setup, tracks)
        headers['Cache-Control'] = 'no-store'
        if format == 'json':
            headers['Content-Disposition'] = 'attachment; filename="session.json"'
            # Preserve the original JSON file formatting for direct downloads.
            content = body if tracks else json.dumps(json.loads(body), allow_nan=False)
            return Response(content, media_type='application/json', headers=headers)
        headers['Content-Disposition'] = 'attachment; filename="trajectory.csv"'
        analysis = RecordedAnalysis(json.loads(body), report_id=recording.video_id)
        return Response(trajectory_csv(analysis), media_type='text/csv', headers=headers)
