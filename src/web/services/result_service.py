from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import secrets

import cv2
from fastapi import HTTPException
from fastapi.responses import JSONResponse
import numpy as np

from ...analysis import metrics
from ...core.bird import OVERHEAD, TrackPlane
from ...core.drivable import mask_origin
from ..measurements import analyse, matrix_for, measure_samples
from . import media
from .activity_catalogue import CatalogueUnavailable
from .recording_store import Recording, RecordingStore, ReportSource, Setup, SetupChanged, Snapshot, TracksChanged
from .report_projection import load_projection, projection_key, save_projection


@dataclass(frozen=True, slots=True)
class Measured:
    """What one analysis stores for one setup revision: its laps and the summary of each car."""

    laps: list[tuple]
    summaries: list[tuple[str, int]]
    length: float | None
    # The finish line the system chose, as analyse reports it. None when the driver placed one.
    finish: dict | None


@dataclass(frozen=True, slots=True)
class Publication:
    """Samples written once under a new analysis id. Only a committed row makes them readable."""

    source: ReportSource
    id: str
    fps: float
    tracks: list[tuple]
    setup: int
    laps: Measured | None

    def discard(self) -> None:
        self.source.tracks_file(self.id).unlink(missing_ok=True)


def _measured(result) -> Measured:
    aligned = result['chrono']['cars']
    laps = []
    for car in result['cars']:
        sectors = aligned[str(car['id'])]['laps']
        for lap in car['laps']:
            split = sectors.get(str(lap['lap_number']))
            laps.append((car['id'], lap['lap_number'], lap['end_time'], lap['lap_time'], lap['start_time'],
                         bool(lap.get('estimated')), lap['missing_frames'], split and json.dumps(split['sectors'])))
    return Measured(laps, [(json.dumps(car['summary']), car['id']) for car in result['cars']],
                    result['chrono'].get('length'), result['finish'] if result['finish']['default'] else None)


def _write_laps(db, analysis: str, setup: str, measured: Measured) -> None:
    db.execute('DELETE FROM lap WHERE analysis=?', (analysis,))
    db.executemany('INSERT INTO lap VALUES(?,?,?,?,?,?,?,?,?)', [(analysis, *lap) for lap in measured.laps])
    db.executemany('UPDATE analysis_track SET summary=? WHERE analysis=? AND track=?',
                   [(summary, analysis, track) for summary, track in measured.summaries])
    db.execute('UPDATE analysis SET laps_setup=?, length=?, finish=? WHERE id=?',
               (setup, measured.length, measured.finish and json.dumps(measured.finish), analysis))


def saved_cars(db, analyses: list[str], *, timed=False) -> dict[str, list[dict]]:
    """Read the lap lists of the given analyses in two queries, without opening their samples.

    timed leaves out the spans without a lap time.
    """
    keys = json.dumps(analyses)
    cars = {}
    for analysis, track, name, alias, summary in db.execute(
            """SELECT analysis, track, name, alias, summary FROM analysis_track
               WHERE analysis IN (SELECT value FROM json_each(?)) ORDER BY rowid""", (keys,)):
        cars.setdefault(analysis, {})[track] = dict(
            track=track, name=alias or name or f'#{track}', laps=[],
            summary=json.loads(summary) if summary else metrics.car_summary([]))
    for analysis, track, number, at, duration, started, estimated, missed, sectors in db.execute(
            """SELECT analysis, track, number, at, duration, started, estimated, missed, sectors FROM lap
               WHERE analysis IN (SELECT value FROM json_each(?)) AND (duration IS NOT NULL OR NOT ?)
               ORDER BY analysis, track, number""", (keys, timed)):
        cars[analysis][track]['laps'].append(dict(
            number=number, duration=duration, estimated=bool(estimated), start=started, end=at,
            missed=missed, sectors=sectors and json.loads(sectors)))
    return {analysis: list(cars.get(analysis, {}).values()) for analysis in analyses}


class ResultService:
    def __init__(self, store: RecordingStore):
        self.store = store

    def stage(self, source: ReportSource, result: dict, analysis: str | None = None) -> Publication:
        """Write the samples file and measure its laps. Readers still see the previous analysis."""
        if not source.owns_tracks(result):
            raise HTTPException(409, 'The saved report does not match this Run source.')
        analysis = analysis or secrets.token_hex(12)
        data = json.dumps(result, allow_nan=False)
        tracks = []
        for car in result['cars']:
            frames = [row['frame'] for row in car['samples'] if row.get('observed', True)]
            tracks.append((car['id'], car.get('name'), min(frames, default=None), max(frames, default=None)))
        source.folder.mkdir(parents=True, exist_ok=True)
        fps = result['video'].get('fps')
        setup = source.setup()
        try:
            with source.tracks_file(analysis).open('x', encoding='utf-8') as stream:
                stream.write(data)
            laps = self._stage_laps(source, result, setup)
        except BaseException:
            source.tracks_file(analysis).unlink(missing_ok=True)
            raise
        return Publication(source, analysis, fps if type(fps) in (int, float) else 0, tracks, setup.revision, laps)

    def _stage_laps(self, source, raw, setup):
        """A new analysis may need new geometry. Only the worker, which has the video, aligns frames here."""
        laps = self._laps(source, raw, setup)
        if laps is None and setup.calibration and isinstance(source, Recording):
            try:
                with self.store.projection_lock:
                    source.verify_current()
                    if source.setup().revision != setup.revision:
                        return None
                    plane = _plane(source, raw, setup)
                    save_projection(source, projection_key(source, raw, setup), plane.ground)
                laps = _measured(analyse(raw, setup.calibration, plane))
            except (ValueError, OSError, TypeError, KeyError, IndexError, ArithmeticError, cv2.error):
                return None
        return laps

    def commit(self, staged: Publication, *, base: str | None = None, receipt: dict | None = None) -> str:
        """Replace the source's analysis, its tracks and its laps in one transaction."""
        source = staged.source
        try:
            with source.catalogue.transaction(write=True) as db:
                current = source.snapshot(expected_tracks=base, db=db)
                # Assignments keep the retired id as history. Its laps and names go with the row.
                db.execute('DELETE FROM analysis WHERE source=?', (source.video_id,))
                db.execute('INSERT INTO analysis(id, source, fps) VALUES(?,?,?)',
                           (staged.id, source.video_id, staged.fps))
                db.executemany('INSERT INTO analysis_track(analysis, track, name, first, last) VALUES(?,?,?,?,?)',
                               [(staged.id, *track) for track in staged.tracks])
                # Laps measured before a concurrent setup edit stay pending for the next report read.
                if staged.laps is not None and staged.setup == current.setup.revision:
                    _write_laps(db, staged.id, staged.setup, staged.laps)
                if receipt and db.execute('UPDATE tracking_receipts SET snapshot=? WHERE id=?',
                                          (json.dumps(receipt), receipt['id'])).rowcount != 1:
                    raise CatalogueUnavailable('Could not save the tracking result reference.')
        except BaseException:
            staged.discard()
            raise
        for old in source.folder.glob('tracks-*.json'):
            if old != source.tracks_file(staged.id):
                try:
                    old.unlink(missing_ok=True)
                except OSError:
                    # A retired file is never read again. The next start removes it.
                    logging.getLogger(__name__).warning('Could not remove %s', old, exc_info=True)
        return staged.id

    def publish(self, source: ReportSource, result: dict, *, base: str | None = None) -> str:
        return self.commit(self.stage(source, result), base=base)

    def save_setup(self, recording: Recording, expected: str | None, **changes) -> Setup:
        """Commit a setup edit, then bring the laps of the current analysis up to it."""
        saved = recording.save_setup(expected, **changes)
        self.refresh_laps(recording)
        return saved

    def _laps(self, source: ReportSource, raw: dict, setup: Setup) -> Measured | None:
        """Laps for one setup. None leaves them pending until the video can supply geometry."""
        cal = setup.calibration
        try:
            if not cal:
                return _measured(analyse(raw, None, timing=setup.timing))
            try:
                projection = load_projection(source, raw, setup)
            except HTTPException:
                # Aligning frames decodes the video. A setup edit leaves that to the report read.
                return None
            return _measured(analyse(raw, cal, projection))
        except (ValueError, OSError, TypeError, KeyError, IndexError, ArithmeticError, cv2.error):
            # The report read explains what is wrong with these samples or this calibration.
            return None

    def refresh_laps(self, source: ReportSource) -> None:
        """Rewrite the laps after a setup change when the saved geometry still applies."""
        try:
            current = source.snapshot()
            if current.analysis is None or current.published:
                return
            raw = source.read_tracks(expected=current.versions.tracks, original_names=True)
        except HTTPException:
            return
        self._save_laps(source, current, self._laps(source, raw, current.setup))

    def _save_laps(self, source, measured: Snapshot, laps) -> None:
        if laps is None:
            return
        try:
            with source.catalogue.transaction(write=True) as db:
                current = source.snapshot(db=db)
                if (current.analysis and current.analysis.id == measured.analysis.id
                        and current.setup.revision == measured.setup.revision):
                    _write_laps(db, current.analysis.id, current.setup.revision, laps)
        except (CatalogueUnavailable, HTTPException):
            # The laps stay marked for the previous setup. The next report read retries.
            logging.getLogger(__name__).warning('Could not save laps for %s', source.video_id, exc_info=True)

    def read(self, source: ReportSource, expected_setup=None, expected_tracks=None):
        """Share a validated snapshot across preview, adoption, editor and downloads."""
        pinned = source.snapshot(expected_setup, expected_tracks)
        versions = pinned.versions
        raw = source.read_tracks(expected=versions.tracks)
        if isinstance(source, Recording):
            report = result = self.measure(source, pinned.setup, raw)
        else:
            report = self.saved_report(source, pinned.setup, raw, prepare=bool(expected_setup and expected_tracks))
            result = report['result']
        body = JSONResponse(report).body
        # The body matches its versions by construction. Still refuse to hand a
        # report to a source that was edited, hidden or rebound while it was measured.
        source.verify_current()
        source.snapshot(versions.setup, versions.tracks)
        if not pinned.published and 'bird_error' not in result:
            # Only a calibration whose geometry needed the video can still be pending here.
            self._save_laps(source, pinned, _measured(result))
        return body, versions

    def lap_samples(self, source, track, number, setup, tracks):
        """Measure one lap from its saved bounds, without building the whole report."""
        if not setup:
            raise SetupChanged()
        if not tracks:
            raise TracksChanged()
        with source.catalogue.transaction() as db:
            pinned = source.snapshot(setup, tracks, db=db)
            lap = pinned.published and db.execute(
                'SELECT started, at FROM lap WHERE analysis=? AND track=? AND number=?',
                (pinned.analysis.id, track, number)).fetchone()
            reference = lap and db.execute("""SELECT track, started, at FROM lap
                WHERE analysis=? AND sectors IS NOT NULL ORDER BY duration LIMIT 1""", (pinned.analysis.id,)).fetchone()
        versions, cal = pinned.versions, pinned.setup.calibration
        if pinned.published and not lap:
            raise HTTPException(404, 'Lap not found.')
        raw = car = None
        if lap:
            raw = source.read_tracks(expected=versions.tracks)
            car = next((c for c in raw['cars'] if c['id'] == track), None)
        try:
            projection = load_projection(source, raw, pinned.setup) if car and cal else None
        except HTTPException:
            car = None
        if not car:
            # Pending laps or missing saved geometry. Measure the whole report as the editor does.
            return self._report_lap(source, track, number, versions)
        try:
            video = _report_video(raw, source.link)
            fps = video['fps']

            def measured(car, start, end):
                # Speed and G need positions on both sides. Measure only the lap and that margin.
                rows = [row.copy() for row in car['samples'] if (start - .5) * fps <= row['frame'] <= (end + .5) * fps]
                measure_samples(rows, fps, cal, projection)
                metrics.acceleration(rows, fps)
                return rows, fps, start, end
            this = measured(car, lap['started'], lap['at'])
            other = reference and next((c for c in raw['cars'] if c['id'] == reference['track']), None)
            aligned = metrics.aligned_lap(measured(other, reference['started'], reference['at']), this) if other else None
        except (ValueError, TypeError, KeyError, ArithmeticError, cv2.error) as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc
        source.snapshot(versions.setup, versions.tracks)
        return _lap_trace(source, video, *this, aligned, cal, projection), versions

    def _report_lap(self, source, track, number, versions):
        body, versions = self.read(source, versions.setup, versions.tracks)
        result = json.loads(body)
        result = result.get('result', result)
        fps = result['video']['fps']
        laps = {(c['id'], l['lap_number']): (c['samples'], fps, l['start_time'], l['end_time'])
                for c in result['cars'] for l in c['laps']}
        if (track, number) not in laps:
            raise HTTPException(404, 'Lap not found.')
        timed = [(sum(l['sectors']), (int(car), int(n))) for car, c in result['chrono']['cars'].items()
                 for n, l in c['laps'].items()]
        aligned = metrics.aligned_lap(laps[min(timed)[1]], laps[track, number]) if timed else None
        return _lap_trace(source, result['video'], *laps[track, number], aligned), versions

    def _prepare_projection(self, source, raw, setup, unavailable):
        """Prepare just the missing measurement geometry, without rendering an editor preview."""
        with self.store.projection_lock:
            try:
                return load_projection(source, raw, setup)
            except HTTPException:
                pass
            try:
                recording = self.store.recording(source.video_id)
            except HTTPException as exc:
                if exc.status_code == 404:
                    raise unavailable from exc
                raise
            if recording.source != source.source:
                raise HTTPException(404, 'Recording not found.')
            recording.verify_setup(setup.version)
            plane = _plane(recording, raw, setup)
            recording.verify_current()
            if not save_projection(recording, projection_key(recording, raw, setup), plane.ground):
                raise unavailable
            return plane.ground

    def saved_report(self, source: ReportSource, setup: Setup, raw: dict, *, prepare: bool = False):
        cal = setup.calibration
        try:
            video = _report_video(raw, source.link)
            if cal:
                try:
                    projection = load_projection(source, raw, setup)
                except HTTPException as exc:
                    if not prepare:
                        raise
                    projection = self._prepare_projection(source, raw, setup, exc)
                result = analyse(raw, cal, projection)
            else:
                result = analyse(raw, None, timing=setup.timing)
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, cv2.error) as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc
        result['video'] = dict(video, calibration=result['calibration'], timing=result.get('timing'))
        return dict(session_id=source.source.session_id, run_id=source.source.run_id, result=result)

    def measure(self, recording: Recording, setup: Setup, raw: dict) -> dict:
        """Return measurements with the exact geometry used for their preview."""
        cal = setup.calibration
        if not cal:
            return analyse(raw, None, timing=setup.timing)
        with self.store.projection_lock:
            # Aligning frames writes one cache per source. Serialize video decoding. A
            # reader that waited here must not replace geometry saved for a newer setup.
            recording.verify_current()
            recording.verify_setup(setup.version)
            try:
                key = projection_key(recording, raw, setup)
                plane = _plane(recording, raw, setup)
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                result = analyse(raw, cal)
                result['bird_error'] = _preview_error(exc)
                return result
            result = analyse(raw, cal, plane)
            recording.verify_current()
            save_projection(recording, key, plane.ground)
            try:
                plane.render(result, recording.video_id, boundary=cal.drive_mask.outer if cal.drive_mask else [])
                result['bird']['maskOrigin'] = mask_origin(plane, result['bird'])
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                # Remove incomplete display coordinates without changing measured values.
                result.pop('bird', None)
                for car in result['cars']:
                    for sample in car['samples']:
                        sample.pop('bev', None)
                result['bird_error'] = _preview_error(exc)
            return result


def _lap_trace(source, video, rows, fps, start, end, aligned=None, cal=None, projection=None):
    """One lap in the shape that a Live lap uses: [seconds, km/h, x, y, starts after a gap].

    x and y are pixels of the overhead map. Without the saved floor geometry they are camera pixels.
    """
    floor = _overhead(source, cal, projection)
    first, last = math.ceil(start * fps), min(video['frames'] - 1, math.floor(end * fps))
    step = max(1, math.ceil((last - first) / 600))
    points, previous = [], None
    for row in rows:
        frame = row['frame']
        if not row['observed'] or not first <= frame <= last or floor and row['world'] is None:
            continue
        gap = previous is None or frame != previous + 1
        previous = frame
        if gap or (frame - first) % step == 0 or frame == last:
            x, y = floor['pixel'](row['world']) if floor else (row['x'], row['y'])
            points.append([frame / fps - start, row['speed'], x, y, gap])
    if aligned:
        for corner in aligned['corners']:
            world = corner.pop('world')
            corner['at'] = floor['pixel'](world) if floor else None
    return dict(points=points, view=source.video_id, aligned=aligned,
                **(floor['view'] if floor else dict(width=video['width'], height=video['height'])))


def _overhead(source, cal, projection):
    """The overhead map that the lap paths are drawn on, or None without the saved floor geometry."""
    if not projection:
        return None
    outer = [list(point) for point in cal.drive_mask.outer] if cal.drive_mask else []
    try:
        saved = json.loads((source.folder / OVERHEAD).read_bytes())
        if (not np.allclose(saved['matrix'], projection.matrix) or saved['lens'] != projection.lens
                or not (source.folder / f"bird-{saved['key']}.jpg").is_file()):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None

    def pixel(world):
        return ((np.asarray(world) - saved['start']) * saved['ppm']).round(2).tolist()
    link = source.source
    circuit = dict(ppm=saved['ppm'], width=saved['width'], height=saved['height'], fit=saved['fit'],
                   gridOrigin=pixel((0, 0)), outer=outer) if saved['fit'] and outer else None
    return dict(pixel=pixel, view=dict(
        width=saved['width'], height=saved['height'], area=[pixel(p) for p in outer],
        finish=[pixel(p) for p in projection.finish], circuit=circuit,
        image=f'/api/activities/{link.session_id}/runs/{link.run_id}/sources/{link.link.id}/map/{saved["key"]}'))


def _plane(recording, raw, setup):
    cal = setup.calibration
    return TrackPlane(recording.path, recording.folder, cal, matrix_for(cal),
                      frame_range=media.tracked_range(raw), lens=setup.lens)


def _report_video(raw, link):
    meta = raw['video']
    fps = meta['fps']
    if (type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0
            or any(type(meta[k]) is not int or meta[k] <= 0 for k in ('width', 'height', 'frames'))
            or raw['end_frame'] >= meta['frames'] or meta['frames'] > 2**32 - 1):
        raise ValueError('Invalid video metadata')
    return dict(meta, name=link.name, duration=meta['frames'] / fps, tracked=True,
                source_start=link.first, source_end=link.last)


def _preview_error(exc):
    if isinstance(exc, ValueError):
        return str(exc)
    return 'Could not generate the overhead view. Check the video and calibration.'
