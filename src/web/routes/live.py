"""Control a local camera or a live phone stream through the desktop API."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from datetime import datetime
import json
import logging
import math
import secrets
import sys
import threading
from typing import Literal

import cv2
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from ...core.bird import read_optional
from ...live.continuous import Continuous
from ...live.devices import cameras
from ...live.receiver import HEIGHT, WIDTH, finish_recording
from ...live.session import CAPTURE_CHANGED, TIMING_STOPPED, LiveSession, storage_full
from ..schemas import Car
from ..services import practice_archive
from ..services.activity_catalogue import CatalogueUnavailable
from ..services.activity_workspace import ActivityWorkspace
from ..services.practice_store import PracticeStore
from ..services.run_analysis import RunAnalysis
from ..services.vehicle_library import VehicleLibrary
from ..services.recording_store import RecordingStore
from ..services.tracking_jobs import TrackingJobs
from ..services.track_library import TrackLibrary
from ..services.track_recognition import TrackRecognition

log = logging.getLogger(__name__)
Point = tuple[float, float]


class LiveStart(BaseModel):
    model_config = ConfigDict(extra='forbid')
    preview: bool = Field(default=False, strict=True)
    activity_id: str = Field(pattern='^[a-f0-9]{24}$')
    automatic: Literal['data', 'photos', 'activity', 'continuous'] | None = None
    scope: Literal['all', 'selected'] | None = None
    name: str = Field('', max_length=120, pattern=r'^[^\x00-\x1f\x7f]*$')
    device_id: str | None = Field(default=None, pattern='^[a-f0-9]{64}$')


class PhotoArchive(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    limit: int | None = Field(ge=0, le=1_000_000)
    revision: int = Field(ge=0)


class RecordPreview(BaseModel):
    model_config = ConfigDict(extra='forbid')
    preview_id: str = Field(pattern='^[a-f0-9]{24}$')


class LiveMarks(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    area: list[Point] = Field(default_factory=list, max_length=40)
    finish: list[Point] = Field(default_factory=list, max_length=2)


class LiveDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    token: str = Field(pattern='^[a-f0-9]{64}$')
    action: Literal['confirm', 'decline']


class LiveCars(BaseModel):
    model_config = ConfigDict(extra='forbid')
    connection: int = Field(ge=1, strict=True)
    frame: int = Field(ge=0, strict=True)
    cars: list[Car] = Field(min_length=1, max_length=6)


class VehicleName(BaseModel):
    model_config = ConfigDict(extra='forbid')
    vehicle: str | None = Field(default=None, pattern='^[a-f0-9]{24}$')
    previous: str = Field('', max_length=60)
    name: str = Field(min_length=1, max_length=60, pattern=r'^[^\x00-\x1f\x7f]+$')
    cross_session: bool = Field(default=False, strict=True)
    previous_cross_session: bool = Field(default=False, strict=True)
    new_shell: bool = Field(default=False, strict=True)
    previous_shell_revision: int = Field(default=1, gt=0, strict=True)


class StintMove(BaseModel):
    model_config = ConfigDict(extra='forbid')
    stint: str = Field(pattern='^[a-f0-9]{24}$')
    previous: int = Field(gt=0, strict=True, le=2147483647)
    revision: int = Field(ge=0, strict=True)
    learn: bool = Field(default=True, strict=True)
    undo: bool = Field(default=False, strict=True)
    target: str | None = Field(pattern='^[a-f0-9]{24}$')


class StintBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    changes: list[StintMove] = Field(min_length=1, max_length=500)


class LiveStop(BaseModel):
    model_config = ConfigDict(extra='forbid')
    save: bool = True


class LiveCamera:
    """At most one live session exists at a time."""

    def __init__(self, queue: TrackingJobs, host: str = '0.0.0.0'):
        self.queue = queue
        self.host = host
        self.lock = threading.Lock()
        self.session: LiveSession | None = None

    def current(self) -> LiveSession:
        session = self.session
        if session is None:
            raise HTTPException(404, 'The live camera is off.')
        return session

    def checked(self, capture_id, preview_id=None) -> LiveSession:
        session = self.current()
        try:
            preview = session.require_capture(capture_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if preview_id is not None and preview_id != preview:
            raise HTTPException(409, CAPTURE_CHANGED)
        return session

    def manual(self, capture_id) -> LiveSession:
        session = self.checked(capture_id)
        if session.practice:
            raise HTTPException(409, 'Automatic timing selects cars.')
        if capture_id != session.recording_id:
            raise HTTPException(409, 'Start recording before selecting cars.')
        return session

    @contextmanager
    def editing_identities(self, conflict='End automatic timing before assigning a car.'):
        with self.lock:
            if self.session:
                raise HTTPException(409, conflict)
            yield

    @contextmanager
    def command(self, capture_id, *, expected=None, preview_id=None):
        """Recheck a previously inspected session before applying a camera command."""
        with self.lock:
            if expected is not None and self.session is not expected:
                raise HTTPException(409, 'The camera or map changed. Check the match again.')
            session = self.checked(capture_id, preview_id)
            try:
                yield session
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc

    @contextmanager
    def opening(self):
        with self.lock:
            if self.session:
                raise HTTPException(409, 'The live camera is already on.')
            self.queue.reserve_capture()
            try:
                yield
            except BaseException:
                self._close_locked()
                raise

    def _close_locked(self):
        try:
            if self.session:
                self.session.stop()
        finally:
            self.release()

    def release(self):
        self.session = None
        self.queue.release_capture()

    def close(self):
        with self.lock:
            if self.session:
                self._close_locked()


def register_live(app: FastAPI, user, store: RecordingStore, queue: TrackingJobs) -> LiveCamera:
    current_user = Depends(user)
    capture_header = Header(None, alias='X-RC-Capture')
    camera = app.state.live = LiveCamera(queue)
    register_practice(app, current_user, store, camera)
    tracks = TrackLibrary(store)

    try:
        PracticeStore.recover_library(ActivityWorkspace(store, 'local'))
    except Exception:
        log.exception('Could not recover previous practice. The next capture will retry.')

    def home(username):
        return store.data_root / 'users' / username

    def remember_finish(username, session, marks):
        if marks and session.finish_scope:
            try:
                tracks.save_live_finish(username, session.finish_scope, session.device.id, marks)
            except (HTTPException, ValueError):
                log.warning('Could not save the confirmed finish for future Runs', exc_info=True)

    def devices():
        try:
            return cameras()
        except OSError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get('/api/live/devices')
    def available_devices(username=current_user):
        inputs = devices()
        return dict(windows=bool(inputs) or sys.platform == 'win32',
                    devices=[dict(id=item.id, name=item.name) for item in inputs])

    @app.get('/api/live')
    def status(username=current_user):
        session = camera.session
        return session.status() if session else {'state': 'off'}

    @app.get('/api/live/photo-archive')
    def photo_archive(username=current_user):
        return practice_archive.read(ActivityWorkspace(store, username).catalogue)

    @app.put('/api/live/photo-archive')
    def save_photo_archive(body: PhotoArchive, username=current_user):
        with camera.editing_identities('Close the live camera before changing the photo limit.'):
            return practice_archive.save(ActivityWorkspace(store, username).catalogue, body.limit, body.revision)

    def initial_marks(username, activity, device, scope):
        # Pinned revisions share a camera setup. Other Sessions keep their own.
        finish_scope = None
        if scope and device:
            revision = activity.track_revision_id
            finish_scope = f'revision:{revision}' if revision else f'session:{activity.id}'
            try:
                marks = tracks.live_finish(username, finish_scope, device.id)
                if marks is not None:
                    return finish_scope, marks
            except (HTTPException, ValueError):
                log.warning('Could not load a saved finish', exc_info=True)
        return finish_scope, read_optional(home(username) / LiveSession.marks_name(device)) or {}

    @app.post('/api/live/start', status_code=201)
    def start(body: LiveStart, username=current_user):
        if body.scope and not body.automatic:
            raise HTTPException(422, 'Choose a storage mode for a live run.')
        if body.preview and (body.automatic or not body.device_id):
            raise HTTPException(422, 'Manual preview requires a local camera.')
        workspace = ActivityWorkspace(store, username)
        activity, _ = workspace.catalogue.get(body.activity_id)
        device = None
        if body.device_id is not None:
            device = next((item for item in devices() if item.id == body.device_id), None)
            if device is None:
                raise HTTPException(404, 'Camera unavailable. Refresh the camera list.')
        with camera.opening():
            practice = None
            if body.automatic:
                journal = PracticeStore(workspace, body.activity_id)
                journal.prepare()
                practice = Continuous(journal, body.automatic, camera=device.id if device else 'stream')
            finish_scope, marks = initial_marks(username, activity, device, body.scope)
            if body.scope:
                journal.begin_run(body.scope, body.name)
            try:
                camera.session = LiveSession(home(username) / 'live', body.activity_id, marks, host=camera.host,
                                             device=device, practice=practice, preview=body.preview,
                                             finish_scope=finish_scope)
            except OSError as exc:
                if body.scope:
                    journal.end_run('interrupted')
                raise HTTPException(503, str(exc)) from exc
            return camera.session.status()

    @app.post('/api/live/record')
    def record(body: RecordPreview, capture_id: str | None = capture_header, username=current_user):
        with camera.command(capture_id) as session:
            session.record(body.preview_id)
            return session.status()

    @app.get('/api/live/frame')
    def frame(connection: int = 0, after: int = -1, username=current_user):
        session = camera.current()
        picture = session.preview(connection, after)
        if picture is None:
            return Response(status_code=204)
        serial, index, data, boxes, preview_id = picture
        headers = {'Cache-Control': 'no-store', 'X-Timed-Cars': json.dumps(boxes),
                   'X-RC-Capture': preview_id or session.recording_id,
                   'X-Connection': str(serial), 'X-Frame': str(index)}
        if preview_id:
            headers['X-Preview-Id'] = preview_id
        return Response(data, media_type='image/jpeg', headers=headers)

    @app.post('/api/live/track', status_code=202)
    def detect_track(reuse_finish: bool = True, preview_id: str | None = None,
                     capture_id: str | None = capture_header, username=current_user):
        with camera.command(capture_id, preview_id=preview_id) as session:
            session.detect_track(reuse_finish=reuse_finish, capture_id=capture_id)
            return session.status()

    @app.get('/api/live/track/{key}')
    def track_image(key: str, username=current_user):
        jpeg = camera.current().track_image(key)
        if not jpeg:
            raise HTTPException(404, 'Track unavailable.')
        return Response(jpeg, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    def proposal(session, key, username):
        try:
            track, query = session.floor(key)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        service = TrackRecognition(store, username, session.activity_id, key)
        result = service.search(query, (key, query['outer'], query['finish']))
        result.update(bird=dict(image='/api/live/track/' + key, ppm=track.ppm,
                                width=track.width, height=track.height, maskOrigin=[0, 0]))
        return service, result, track

    @app.get('/api/live/matches/{key}')
    def match_live(key: str, username=current_user):
        return proposal(camera.current(), key, username)[1]

    @app.post('/api/live/matches/{key}')
    def review_live(key: str, body: LiveDecision, capture_id: str | None = capture_header, username=current_user):
        session = camera.checked(capture_id)
        service, result, track = proposal(session, key, username)
        accepted = body.action == 'confirm'
        finish = []
        if accepted and result['status'] == 'review':
            try:
                finish = track.camera_line(result['candidates'][0]['finish'])
            except (cv2.error, ValueError):
                pass
        with camera.command(capture_id, expected=session) as session:
            saved = session.review(key, service.query, lambda: service.decide(body.token, accepted),
                                   accepted, finish)
            remember_finish(username, session, saved)
            return session.status()

    @app.put('/api/live/marks')
    def marks(body: LiveMarks, track_id: str | None = None, begin: bool = False,
              preview_id: str | None = None, capture_id: str | None = capture_header, username=current_user):
        if any(not (0 <= x <= WIDTH and 0 <= y <= HEIGHT) for x, y in (*body.area, *body.finish)):
            raise HTTPException(422, 'Points must be inside the video.')
        if len(body.area) in (1, 2):
            raise HTTPException(422, 'The track area needs at least three points.')
        if len(body.finish) == 1 or (body.finish and math.dist(*body.finish) < 2):
            raise HTTPException(422, 'A finish line needs two endpoints.')
        with camera.command(capture_id, preview_id=preview_id) as session:
            saved = session.set_marks(body.area, body.finish, track_id=track_id, begin=begin, capture_id=capture_id)
            remember_finish(username, session, saved)
            store.atomic_json(home(username) / session.marks_name(session.device), body.model_dump())
        if session.run and track_id and begin:
            try:
                _, query = session.floor(track_id, active=True)
                TrackRecognition(store, username, session.activity_id, track_id).remember(query)
            except (HTTPException, ValueError):
                log.warning('Could not retain a Session reference for matching')
        return session.status()

    @app.post('/api/live/arm')
    def arm(selected_only: bool = False, capture_id: str | None = capture_header, username=current_user):
        with camera.command(capture_id) as session:
            saved = session.arm(selected_only=selected_only)
            remember_finish(username, session, saved)
            return session.status()

    @app.post('/api/live/choose/{token}', status_code=202)
    def choose(token: str, capture_id: str | None = capture_header, username=current_user):
        with camera.command(capture_id) as session:
            session.choose(token)
            return {'accepted': True}

    @app.get('/api/live/find')
    def find(connection: int, frame: int, capture_id: str | None = capture_header, username=current_user):
        session = camera.manual(capture_id)
        try:
            return session.find_cars(connection, frame)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post('/api/live/cars')
    def cars(body: LiveCars, capture_id: str | None = capture_header, username=current_user):
        session = camera.manual(capture_id)
        if len({car.id for car in body.cars}) != len(body.cars):
            raise HTTPException(422, 'Car IDs must be unique.')
        for car in body.cars:
            x, y, w, h = car.bbox
            if w < 4 or h < 4 or x < 0 or y < 0 or x + w > WIDTH or y + h > HEIGHT:
                raise HTTPException(422, 'Each selection box must fit inside the picture.')
        try:
            session.select_cars(body.connection, body.frame, [car.model_dump() for car in body.cars])
        except (ValueError, cv2.error) as exc:
            detail = str(exc) if isinstance(exc, ValueError) else 'Cannot track this selection. Try another picture.'
            raise HTTPException(422, detail) from exc
        return session.status()

    def stop_capture(session):
        try:
            parts = session.stop()
        except Exception as exc:
            storage_error = isinstance(exc, (CatalogueUnavailable, OSError)) or storage_full(exc)
            if not session.timing_failed or not storage_error:
                raise
        else:
            if not session.timing_failed:
                return parts
        headers = {'X-Timing-Failed': '1'}
        if session.timing_failure:
            headers['X-Timing-Failure'] = session.timing_failure
        raise HTTPException(503, TIMING_STOPPED, headers=headers)

    @app.post('/api/live/stop')
    def stop(body: LiveStop, capture_id: str | None = capture_header, username=current_user):
        with camera.lock:
            session = camera.checked(capture_id)
            if session.practice and not body.save:
                raise HTTPException(409, 'Automatic timing saves as you drive.')
            try:
                parts = stop_capture(session)
                return finish(session, parts, body.save, username)
            finally:
                camera.release()

    def finish(session, parts, save, username):
        workspace = ActivityWorkspace(store, username)
        saved, failed = [], 0
        for part, times in parts:
            if save:
                name = f'{secrets.token_hex(4)}_Live {datetime.now():%Y-%m-%d %H%M%S}.mp4'
                target = store.videos_dir(username) / name
                try:
                    finish_recording(part, target, times)
                    asset = store.asset_id(name)
                    _, version = workspace.catalogue.get(session.activity_id)
                    activity, _ = workspace.import_run(session.activity_id, asset, version)
                    saved.append(activity.runs[-1].sources[0].id)
                except Exception:
                    # Keep the received file. It is the only copy of this outing.
                    log.exception('Could not save live recording %s', part)
                    failed += 1
                    continue
            part.unlink(missing_ok=True)
        if failed:
            raise HTTPException(500, 'Could not add the live recording to the session. '
                                     f'The received video is in {session.folder}.')
        return dict(sources=saved, session=workspace.present([workspace.catalogue.get(session.activity_id)])[0])

    return camera


def register_practice(app: FastAPI, current_user, store: RecordingStore, camera: LiveCamera):
    """Read committed timing independently of camera operation. Serialize edits with capture."""
    @app.get('/api/practice/{key}/runs/{run}')
    def analysis(key: str, run: str, after: int = 0, username=current_user):
        return RunAnalysis(ActivityWorkspace(store, username), key, run).summary(after)

    @app.get('/api/practice/{key}/runs/{run}/laps/{stint}/{number}')
    def trace(key: str, run: str, stint: str, number: int, username=current_user):
        return RunAnalysis(ActivityWorkspace(store, username), key, run).trace(stint, number)

    @app.get('/api/practice/{key}/runs/{run}/laps/{stint}/{number}/video')
    def lap_video(key: str, run: str, stint: str, number: int, username=current_user):
        return RunAnalysis(ActivityWorkspace(store, username), key, run).video(stint, number)

    @app.get('/api/practice/{key}/runs/{run}/laps/{stint}/{number}/video/{source}')
    def lap_part(key: str, run: str, stint: str, number: int, source: str, username=current_user):
        path = RunAnalysis(ActivityWorkspace(store, username), key, run).video(stint, number, source)
        return FileResponse(path, media_type='video/mp4', headers={'Cache-Control': 'private, no-store'})

    def journal_for(key, username):
        return PracticeStore(ActivityWorkspace(store, username), key)

    @app.get('/api/practice/{key}/laps')
    def laps(key: str, before: int | None = Query(None, gt=0, le=2**63 - 1),
             limit: int = Query(25, ge=1, le=100), username=current_user):
        return journal_for(key, username).laps(before, limit)

    @app.get('/api/practice/{key}')
    def history(key: str, username=current_user):
        return journal_for(key, username).history()


def register_vehicles(app: FastAPI, current_user, store: RecordingStore, camera: LiveCamera | None):
    """Offer the owner's directory even when device access is unavailable."""
    def library(key, username):
        return VehicleLibrary(PracticeStore(ActivityWorkspace(store, username), key))

    @app.get('/api/practice/{key}/identities/summary')
    def identity_summary(key: str, username=current_user):
        return library(key, username).summary()

    @app.get('/api/practice/{key}/identities')
    def identities(key: str, username=current_user):
        return library(key, username).read()

    @app.post('/api/practice/{key}/identities')
    def name_vehicle(key: str, body: VehicleName, username=current_user):
        with camera.editing_identities() if camera else nullcontext():
            vehicles = library(key, username)
            options = body.model_dump(exclude={'vehicle', 'name', 'previous'}, exclude_unset=True)
            vehicles.save_name(body.vehicle, body.name, body.previous, **options)
        return vehicles.read()

    if camera is None:
        return

    @app.get('/api/practice/{key}/photos/{stint}')
    def photo(key: str, stint: str, username=current_user):
        data = library(key, username).photo(stint)
        return Response(data, media_type='image/jpeg', status_code=200 if data else 204,
                        headers={'Cache-Control': 'private, no-store'})

    @app.delete('/api/practice/{key}/photos/{stint}')
    def delete_photo(key: str, stint: str, revision: int = Query(ge=0),
                     shell_revision: int = Query(ge=1), username=current_user):
        with camera.editing_identities():
            vehicles = library(key, username)
            vehicles.delete_photo(stint, revision, shell_revision)
        return vehicles.read()

    @app.patch('/api/practice/{key}/identities')
    def move_stints(key: str, body: StintBatch, username=current_user):
        with camera.editing_identities():
            vehicles = library(key, username)
            vehicles.move(body.changes)
        return vehicles.read()
