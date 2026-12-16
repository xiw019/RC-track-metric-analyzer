from __future__ import annotations

import json

from fastapi import Depends, FastAPI, HTTPException, Response

from ...analysis.trajectory_csv import trajectory_csv
from ..services.result_service import ResultService


def register_exports(app: FastAPI, user, service: ResultService):
    current_user = Depends(user)

    @app.get('/api/videos/{video_id}/export/{format}')
    def export(video_id: str, format: str, username=current_user):
        analysis = service.result_for(username, video_id)
        if format == 'json':
            return Response(
                json.dumps(analysis.payload, allow_nan=False),
                media_type='application/json',
                headers={'Content-Disposition': 'attachment; filename="session.json"'},
            )
        if format != 'csv':
            raise HTTPException(404, 'Unknown format.')
        return Response(
            trajectory_csv(analysis),
            media_type='text/csv',
            headers={'Content-Disposition': 'attachment; filename="trajectory.csv"'},
        )
