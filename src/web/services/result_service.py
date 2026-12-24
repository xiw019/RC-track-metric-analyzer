from __future__ import annotations

import json
import math

import cv2
from fastapi import HTTPException
from fastapi.responses import JSONResponse
import numpy as np

from ...core.bird import TrackPlane
from ...core.drivable import mask_origin
from ..measurements import analyse, matrix_for
from . import media, measurement_index
from .activity_catalogue import ActivityCatalogue, CatalogueUnavailable
from .recording_assignments import assigned_vehicles
from .recording_store import Recording, RecordingStore, ReportSource, SetupChanged, TracksChanged
from .report_cache import ReportCache, revision
from .report_projection import ProjectionFiles, alignment_stamp, load_projection, projection_key, save_projection


class ResultService:
    def __init__(self, store: RecordingStore):
        self.store = store
        self.cache = ReportCache()

    def read(self, source: ReportSource, expected_setup=None, expected_tracks=None, *, summary=False):
        """Share a validated snapshot across preview, adoption, editor and downloads."""
        with self.store.lock:
            versions = source.report_versions(expected_setup, expected_tracks)
            before = revision(source, versions)
        body = self.cache.get(source, before) if before else None
        publish = summary or isinstance(source, Recording) or bool(expected_setup and expected_tracks)
        if body is not None:
            source.verify_current()
            if publish:
                self._index(source, versions, body)
            return body, versions

        tracks = versions.tracks
        if isinstance(source, Recording):
            report, products = self.measure(source, expected=tracks)
        else:
            report, prepared = self.saved_report(source, tracks, prepare=bool(expected_setup and expected_tracks))
            products = None
            if before and prepared:
                before = before._replace(saved_motion=prepared)
        body = JSONResponse(report).body
        with self.store.lock:
            source.verify_setup(versions.setup)
            source.verify_tracks(versions.tracks)
            after = revision(source, versions) if before else None
            self.cache.remember(source, before, after, products, report, body)
        if publish and 'bird_error' not in report:
            self._index(source, versions, body, report)
        return body, versions

    def _index(self, source, versions, body, report=None):
        """Retry a missing publication on a warm read without repeating measurement."""
        catalogue = ActivityCatalogue(source.owner_root)
        try:
            with catalogue.transaction(timeout=0) as db:
                indexed = measurement_index.lookup(db, source)
                if measurement_index.matches(indexed, versions.tracks, versions.setup):
                    return
            if report is None:
                report = json.loads(body)
            result = report.get('result', report)
            original = (source.read_tracks(guard=self.store.lock, expected=versions.tracks, original_names=True)
                        if ':' in versions.tracks else result)
            facts = measurement_index.compact(result, {c['id']: c.get('name') for c in original['cars']})
            with self.store.lock:
                source.verify_setup(versions.setup)
                source.verify_tracks(versions.tracks)
                with catalogue.transaction(write=True, timeout=0) as db:
                    measurement_index.publish(db, source, versions, facts)
        except CatalogueUnavailable:
            # Live owns the writer. Run and Session both show publication as
            # pending until a validated reread or explicit adoption succeeds.
            return

    def _summary(self, source, setup, tracks):
        """Read the lap list and confirmed identities in the same catalogue snapshot."""
        catalogue = ActivityCatalogue(source.owner_root)
        owner = source.source
        with self.store.lock:
            versions = source.report_versions(setup, tracks)
            with catalogue.transaction() as db:
                if owner != catalogue.bound_recording(db, owner.link.id):
                    raise HTTPException(404, 'Recording not found.')
                indexed = measurement_index.lookup(db, source)
                info = measurement_index.read(indexed, source, versions.tracks, versions.setup)
                if info is None:
                    return None
                scope = (owner.run_id, source.video_id, versions.tracks.partition(':')[0])
                assigned = assigned_vehicles(db, owner.session_id, [scope]).get(source.video_id, {})
        return dict(info, assigned=assigned, link_id=source.video_id,
                    session_id=owner.session_id, run_id=owner.run_id), versions

    def summary(self, source, setup, tracks):
        saved = self._summary(source, setup, tracks)
        if saved is not None:
            return saved
        # Build missing facts outside the read transaction and recheck the exact generation.
        _, versions = self.read(source, setup, tracks, summary=True)
        saved = self._summary(source, versions.setup, versions.tracks)
        if saved is None:
            raise CatalogueUnavailable('Timing summary pending. Try again.')
        return saved

    def lap_samples(self, source, track, number, setup, tracks):
        if not setup:
            raise SetupChanged()
        if not tracks:
            raise TracksChanged()
        body, versions = self.read(source, setup, tracks)
        result = json.loads(body)['result']
        car = next((c for c in result['cars'] if c['id'] == track), None)
        lap = car and next((l for l in car['laps'] if l['lap_number'] == number), None)
        if not lap:
            raise HTTPException(404, 'Lap not found.')
        video = result['video']
        first = math.ceil(lap['start_time'] * video['fps'])
        last = math.floor(lap['end_time'] * video['fps'])
        samples = [dict(frame=r['frame'], x=r['x'], y=r['y'], speed=r['speed'], observed=True)
                   for r in car['samples'] if r['observed'] and first <= r['frame'] <= last]
        return dict(session_id=source.source.session_id, run_id=source.source.run_id,
                    link_id=source.video_id, track=track, number=number, samples=samples,
                    width=video['width'], height=video['height'], frames=video['frames']), versions

    def _prepare_projection(self, source, raw, cal, unavailable):
        """Prepare just the missing measurement geometry, without rendering an editor preview."""
        with self.store.projection_lock:
            try:
                return load_projection(source, raw, cal), None
            except HTTPException:
                pass
            try:
                recording = self.store.recording(source.owner, source.video_id)
            except HTTPException as exc:
                if exc.status_code == 404:
                    raise unavailable from exc
                raise
            if recording.source != source.source or recording.calibration() != cal:
                raise SetupChanged()
            key = projection_key(recording, raw, cal)
            plane = _plane(recording, raw, cal)
            recording.verify_current()
            saved = save_projection(recording, raw, cal, key, plane.ground)
            if not saved:
                raise unavailable
            return plane.ground, saved

    def saved_report(self, source: ReportSource, tracks: str, *, prepare: bool = False):
        prepared = None
        try:
            raw = source.read_tracks(guard=self.store.lock, expected=tracks)
            video = _report_video(raw, source.view)
            cal, timing = source.report_setup()
            if cal:
                try:
                    projection = load_projection(source, raw, cal)
                except HTTPException as exc:
                    if not prepare:
                        raise
                    projection, prepared = self._prepare_projection(source, raw, cal, exc)
                result = analyse(raw, cal, projection)
            else:
                result = analyse(raw, None, timing=timing)
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, cv2.error) as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc
        source.verify_current()
        result['video'] = dict(video, calibration=result['calibration'], timing=result.get('timing'))
        return dict(session_id=source.source.session_id, run_id=source.source.run_id, result=result), prepared

    def measure(self, recording: Recording, *, expected: str | None = None) -> tuple[dict, ProjectionFiles | None]:
        """Return measurements with the exact geometry used for their preview."""
        cal, timing = recording.report_setup()
        if cal:
            result, products = self._project(recording, cal, expected)
        else:
            raw = recording.read_tracks(guard=self.store.lock, expected=expected)
            result = analyse(raw, None, timing=timing)
            products = None
        recording.verify_current()
        return result, products

    def _project(self, recording: Recording, cal, expected: str | None) -> tuple[dict, ProjectionFiles | None]:
        with self.store.projection_lock:
            # A newer request may have prepared offline geometry while this one waited.
            # Verify the camera and read the tracks only after taking the projection lock.
            recording.verify_current()
            with self.store.lock:
                if recording.calibration() != cal:
                    raise SetupChanged()
            raw = recording.read_tracks(guard=self.store.lock, expected=expected)
            try:
                key = projection_key(recording, raw, cal)
                plane = _plane(recording, raw, cal)
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                result = analyse(raw, cal)
                result['bird_error'] = _preview_error(exc)
                return result, None

            try:
                alignment = alignment_stamp(recording.folder)
            except OSError:
                alignment = None
            result = analyse(raw, cal, plane)
            recording.verify_current()
            saved = save_projection(recording, raw, cal, key, plane.ground)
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
                return result, None
            files = ProjectionFiles(saved, *alignment) if saved and alignment and alignment[0] else None
            return result, files


def _plane(recording, raw, cal):
    return TrackPlane(recording.path, recording.folder, cal, matrix_for(cal),
                      frame_range=media.tracked_range(raw))


def _report_video(raw, view):
    meta = raw['video']
    fps = meta['fps']
    if (type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0
            or any(type(meta[k]) is not int or meta[k] <= 0 for k in ('width', 'height', 'frames'))
            or media.tracked_range(raw)[1] >= meta['frames'] or meta['frames'] > 2**32 - 1):
        raise ValueError('Invalid video metadata')
    return dict(meta, name=view.name, duration=meta['frames'] / fps, tracked=True,
                source_start=view.first, source_end=view.last)


def _preview_error(exc):
    if isinstance(exc, ValueError):
        return str(exc)
    return 'Could not generate the overhead view. Check the video and calibration.'
