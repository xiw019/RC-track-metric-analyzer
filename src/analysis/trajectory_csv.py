"""Write the existing trajectory format with vehicle specific lap timing."""

import csv
import io

from .recorded import RecordedAnalysis


def trajectory_csv(analysis: RecordedAnalysis) -> str:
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
    fps = analysis.payload['video']['fps']
    for vehicle, rows in analysis.vehicle_rows():
        name = vehicle.name
        # Keep the display name as text in spreadsheet applications.
        if name.lstrip().startswith(('=', '+', '-', '@')):
            name = "'" + name
        laps = vehicle.laps_at_frames(row['frame'] for row in rows)
        for row, lap in zip(rows, laps, strict=True):
            timing = (
                (lap.number, lap.duration_s, int(lap.has_gaps), int(lap.estimated))
                if lap is not None
                else ('', '', '', '')
            )
            hit = row.get('recovery', {})
            xy = ['', ''] if row.get('state') == 'lost' else [row['x'], row['y']]
            writer.writerow(
                [
                    vehicle.id,
                    row['frame'],
                    row['frame'] / fps,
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
    return buffer.getvalue()
