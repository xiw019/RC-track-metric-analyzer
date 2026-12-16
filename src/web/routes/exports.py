from __future__ import annotations

import csv
import io
import json

from fastapi import Depends, FastAPI, HTTPException, Response

from ..services.result_service import ResultService


def register_exports(app: FastAPI, user, service: ResultService):
    current_user = Depends(user)

    @app.get('/api/videos/{video_id}/export/{format}')
    def export(video_id: str, format: str, username=current_user):
        result = service.result_for(username, video_id)
        if format == 'json':
            return Response(
                json.dumps(result, allow_nan=False),
                media_type='application/json',
                headers={'Content-Disposition': 'attachment; filename="session.json"'},
            )
        if format != 'csv':
            raise HTTPException(404, 'Unknown format.')
        buffer = io.StringIO(newline='')
        writer = csv.writer(buffer)
        writer.writerow(
            [
                'car_id',
                'frame',
                'time_s',
                'x_px',
                'y_px',
                'state',
                'observed',
                'x_m',
                'y_m',
                'speed_kmh',
                'rf_x_px',
                'rf_y_px',
                'rf_score',
                'rf_x_m',
                'rf_y_m',
                'accel_m_s2',
                'phase',
                'g_long',
                'g_lat',
                'g_total',
                'turn_rate_dps',
                'lap_number',
                'lap_time_s',
                'lap_has_gaps',
                'lap_estimated',
                'car_name',
                'reidentified',
            ]
        )
        for car in result['cars']:
            name = car.get('name', '')
            # Keep the display name as text in spreadsheet applications.
            if name.lstrip().startswith(('=', '+', '-', '@')):
                name = "'" + name
            # Each crossing starts the next lap. Partial laps are left blank.
            remaining = iter(car['laps'])
            lap = next(remaining, None)
            for row in car['samples']:
                while lap and row['frame'] >= lap['end_frame']:
                    lap = next(remaining, None)
                timing = (
                    (lap['lap_number'], lap['lap_time'], int(lap['has_gaps']), int(lap['estimated']))
                    if (lap and row['frame'] >= lap['start_frame'])
                    else ('', '', '', '')
                )
                hit = row.get('recovery', {})
                xy = ['', ''] if row.get('state') == 'lost' else [row['x'], row['y']]
                writer.writerow(
                    [
                        car['id'],
                        row['frame'],
                        row['frame'] / result['video']['fps'],
                        *xy,
                        row['state'],
                        int(row['observed']),
                        *(row['world'] or ['', '']),
                        row['speed'],
                        hit.get('x'),
                        hit.get('y'),
                        hit.get('score'),
                        *(hit.get('world') or ['', '']),
                        row['accel'],
                        row['phase'],
                        row['g_long'],
                        row['g_lat'],
                        row['g_total'],
                        row['turn_rate_dps'],
                        *timing,
                        name,
                        int(row.get('reidentified', False)),
                    ]
                )
        return Response(
            buffer.getvalue(),
            media_type='text/csv',
            headers={'Content-Disposition': 'attachment; filename="trajectory.csv"'},
        )
