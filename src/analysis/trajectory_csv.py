"""Write the existing trajectory format with vehicle specific lap timing."""

from collections.abc import Iterable, Iterator
import csv
import io


def laps_at_frames(laps: Iterable[dict], frames: Iterable[int]) -> Iterator[dict | None]:
    """Match ordered frames in one pass. A shared crossing starts the next lap."""
    laps = iter(laps)
    lap = next(laps, None)
    for frame in frames:
        while lap is not None:
            start, end = lap.get('start_frame'), lap.get('end_frame')
            if start is not None and end is not None and frame < end:
                break
            lap = next(laps, None)
        yield lap if lap and lap.get('start_frame') is not None and frame >= lap['start_frame'] else None


def trajectory_csv(result: dict) -> str:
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
    fps = result['video']['fps']
    for car in result['cars']:
        rows = car['samples']
        name = car.get('name', '')
        # Keep the display name as text in spreadsheet applications.
        if name.lstrip().startswith(('=', '+', '-', '@')):
            name = "'" + name
        laps = laps_at_frames(car['laps'], (row['frame'] for row in rows))
        for row, lap in zip(rows, laps, strict=True):
            timing = (
                (lap['lap_number'], lap['lap_time'], int(lap.get('has_gaps', False)), int(lap.get('estimated', False)))
                if lap is not None
                else ('', '', '', '')
            )
            hit = row.get('recovery', {})
            xy = ['', ''] if row.get('state') == 'lost' else [row['x'], row['y']]
            writer.writerow(
                [
                    car['id'],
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
