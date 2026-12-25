"""Manage activities, Runs and their owned recording sources."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import replace
from datetime import date
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ...domain.activity import ActivitySession, Event, Run
from ..schemas import VehicleId, VehicleLabel
from ..services.activity_catalogue import CatalogueUnavailable, Conflict, NotFound
from ..services.activity_workspace import ActivityWorkspace
from ..services.recording_assignments import recording_assignments
from ..services.recording_store import RecordingStore
from ..services.run_results import run_metrics, run_results, standings
from ..services.track_library import TrackLibrary
from ..services.tracking_jobs import TrackingJobs
from .recordings import SETUP_HEADER, TRACKS_HEADER, setup_header


class ActivityName(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=120, pattern=r'^[^\x00-\x1f\x7f]+$')


class Revision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    version: int = Field(strict=True, ge=1)


class EventUpdate(ActivityName, Revision):
    pass


class AdoptResult(Revision):
    adopted: str = Field(pattern='^(live|[a-f0-9]{24})$')


class VideoImport(ActivityName):
    date: date
    asset_id: str = Field(pattern='^[a-f0-9]{24}$')


class ActivityDraft(ActivityName):
    date: date
    kind: Literal['practice', 'testing', 'qualifying', 'race'] = 'practice'
    event_id: str | None = Field(None, pattern='^[a-f0-9]{24}$')
    track_name: str = Field('', max_length=120)
    notes: str = Field('', max_length=4000)
    track_revision_id: str | None = Field(None, pattern='^[a-f0-9]{24}$')


class ActivityUpdate(ActivityDraft, Revision):
    pass


class RunDraft(ActivityName, Revision):
    notes: str = Field('', max_length=4000)


class RunCreate(RunDraft):
    name: str = Field('', max_length=120, pattern=r'^[^\x00-\x1f\x7f]*$')


class RunOrder(Revision):
    ids: list[str]


class RunImport(Revision):
    asset_id: str = Field(pattern='^[a-f0-9]{24}$')


class LinkDraft(RunImport):
    start_frame: int | None = Field(None, strict=True, ge=0)
    end_frame: int | None = Field(None, strict=True, ge=0)


class TrackChange(BaseModel):
    model_config = ConfigDict(extra='forbid')
    track: int = Field(strict=True, ge=1)
    revision: int = Field(strict=True, ge=0)
    vehicle: VehicleId | None
    undo: bool = Field(False, strict=True)


class TrackBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    tracks_version: str = Field(min_length=1, max_length=160)
    changes: list[TrackChange] = Field(min_length=1, max_length=500)
    new_name: VehicleLabel | None = None


def register_activities(app: FastAPI, user, store: RecordingStore, queue: TrackingJobs, reports):
    tracks = TrackLibrary(store)

    def workspace(owner: str = Depends(user)):
        return ActivityWorkspace(store, owner)

    current = Depends(workspace)

    @app.exception_handler(NotFound)
    @app.exception_handler(Conflict)
    @app.exception_handler(CatalogueUnavailable)
    async def catalogue_error(request, exc):
        status = 404 if isinstance(exc, NotFound) else 409 if isinstance(exc, Conflict) else 503
        return JSONResponse({'detail': str(exc)}, status_code=status)

    def events_version(owner: str, items: list[dict]) -> str:
        return hashlib.sha256(json.dumps([owner, items], ensure_ascii=False).encode()).hexdigest()

    @app.get('/api/events')
    def events(response: Response, ws=current):
        items = ws.catalogue.events()
        response.headers['X-Events-Version'] = events_version(ws.owner, items)
        response.headers['Cache-Control'] = 'private, no-store'
        return items

    @app.post('/api/events', status_code=201)
    def new_event(body: ActivityName, ws=current):
        return ws.catalogue.save_event(Event(secrets.token_hex(12), body.name))

    @app.put('/api/events/{key}')
    def edit_event(key: str, body: EventUpdate, ws=current):
        return ws.catalogue.save_event(Event(key, body.name), body.version)

    @app.get('/api/activities')
    def activities(request: Request, response: Response, ws=current):
        index = request.headers.get('X-RC-Index') == '1'
        selected = request.headers.get('X-RC-Selected') if index else None
        items = ws.read(selected, index=index)
        response.headers['Vary'] = 'X-RC-Index, X-RC-Selected, X-Check-Libraries'
        response.headers['Cache-Control'] = 'private, no-store'
        if request.headers.get('X-Check-Libraries') == '1':
            # The hints are optional. A busy or broken library must never hide Runs.
            try:
                response.headers['X-Events-Version'] = events_version(ws.owner, ws.catalogue.events(timeout=0))
            except (CatalogueUnavailable, TypeError, ValueError):
                pass
            try:
                response.headers['X-Tracks-Version'] = tracks.tracks_version(ws.owner)
            except (HTTPException, TypeError, ValueError):
                pass
        return items

    @app.get('/api/activities/{key}')
    def activity(key: str, response: Response, ws=current):
        response.headers['Cache-Control'] = 'private, no-store'
        return ws.read(key)[0]

    @app.get('/api/activity-trash')
    def trash(ws=current):
        return ws.catalogue.trash_items()

    @app.post('/api/activity-trash/{entry}/restore')
    def restore(entry: str, ws=current):
        return ws.present([ws.catalogue.restore(entry)])[0]

    def move_to_trash(ws, key: str, version: int, run_id: str | None = None):
        camera = getattr(app.state, 'live', None)
        if camera is None:
            return trash_inactive(ws, key, version, run_id)
        with camera.lock:
            if camera.session and camera.session.activity_id == key:
                raise Conflict('Close the live camera before moving this item to Trash.')
            return trash_inactive(ws, key, version, run_id)

    def trash_inactive(ws, key, version, run_id):
        session, latest = ws.catalogue.get(key)
        if version != latest:
            raise Conflict('This session changed. Reopen it before saving.')
        position = None
        runs = session.runs
        if run_id is not None:
            position = next((i for i, run in enumerate(runs) if run.id == run_id), None)
            if position is None:
                raise NotFound('Run not found.')
            runs = (runs[position],)
        sources = {link.id for run in runs for link in run.sources}
        with queue.idle_recordings(ws.owner, sources, 'Finish tracking before moving this item to Trash.'):
            entry, remaining = ws.catalogue.move_to_trash(session, version, position)
        return dict(id=entry, session=ws.present([(remaining, version + 1)])[0] if remaining else None)

    @app.post('/api/activities/{key}/trash')
    def trash_session(key: str, body: Revision, ws=current):
        return move_to_trash(ws, key, body.version)

    @app.post('/api/activities/{key}/runs/{run_id}/trash')
    def trash_run(key: str, run_id: str, body: Revision, ws=current):
        return move_to_trash(ws, key, body.version, run_id)

    def save(ws, session, version=None):
        revision = session.track_revision_id
        if revision and tracks.revision(ws.owner, revision) is None:
            raise NotFound('Track revision not found.')
        saved = ws.catalogue.save(session, version)
        return ws.present([(session, saved)])[0]

    def attached(ws, attach, *source):
        try:
            record = attach(*source)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, 'Check the recording and frame range.') from exc
        return ws.present([record])[0]

    @app.post('/api/activities', status_code=201)
    def new_activity(body: ActivityDraft, ws=current):
        return save(ws, ActivitySession(id=secrets.token_hex(12), **body.model_dump()))

    @app.post('/api/activities/import', status_code=201)
    def import_session(body: VideoImport, ws=current):
        return attached(ws, ws.import_session, body.name, body.date, body.asset_id)

    @app.put('/api/activities/{key}')
    def edit_activity(key: str, body: ActivityUpdate, ws=current):
        session, _ = ws.catalogue.get(key)
        return save(ws, replace(session, **body.model_dump(exclude={'version'})), body.version)

    @app.post('/api/activities/{key}/runs', status_code=201)
    def new_run(key: str, body: RunCreate, ws=current):
        session, _ = ws.catalogue.get(key)
        run = Run(secrets.token_hex(12), body.name or session.next_run_name(), body.notes)
        return save(ws, session.add_run(run), body.version)

    @app.post('/api/activities/{key}/runs/import', status_code=201)
    def import_run(key: str, body: RunImport, ws=current):
        return attached(ws, ws.import_run, key, body.asset_id, body.version)

    @app.put('/api/activities/{key}/order')
    def reorder_runs(key: str, body: RunOrder, ws=current):
        session, _ = ws.catalogue.get(key)
        try:
            ordered = session.reorder_runs(body.ids)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return save(ws, ordered, body.version)

    @app.get('/api/activities/{key}/standings')
    def session_standings(key: str, response: Response, ws=current):
        response.headers['Cache-Control'] = 'private, no-store'
        return standings(ws, key)

    @app.get('/api/activities/{key}/runs/{run_id}/results')
    def results(key: str, run_id: str, response: Response, ws=current):
        response.headers['Cache-Control'] = 'private, no-store'
        return run_results(ws, key, run_id)

    @app.get('/api/activities/{key}/runs/{run_id}/metrics')
    def metrics(key: str, run_id: str, response: Response, ws=current,
                source: str | None = Query(None, pattern='^(live|[a-f0-9]{24})$'),
                tracks: str | None = Header(None, alias=TRACKS_HEADER), setup: str | None = setup_header):
        """Stored lap and car metrics of one Run, for a recording and for a Live capture."""
        response.headers['Cache-Control'] = 'private, no-store'
        revision, body = run_metrics(ws, key, run_id, source=source, pins=(tracks, setup), service=reports)
        if body['source'] != 'live':
            response.headers[TRACKS_HEADER], response.headers[SETUP_HEADER] = revision.split('.')
        return body

    @app.put('/api/activities/{key}/runs/{run_id}/results')
    def adopt_result(key: str, run_id: str, body: AdoptResult, ws=current):
        return run_results(ws, key, run_id, change=body, service=reports)

    assignments = '/api/activities/{session_id}/runs/{run_id}/sources/{link_id}/assignments'

    @app.get(assignments)
    def read_assignments(session_id: str, run_id: str, link_id: str, response: Response, ws=current):
        response.headers['Cache-Control'] = 'private, no-store'
        return recording_assignments(ws, session_id, run_id, link_id)

    @app.patch(assignments)
    def assign_tracks(session_id: str, run_id: str, link_id: str, body: TrackBatch, ws=current):
        return recording_assignments(ws, session_id, run_id, link_id, change=body)

    @app.put('/api/activities/{key}/runs/{run_id}')
    def edit_run(key: str, run_id: str, body: RunDraft, ws=current):
        session, _ = ws.catalogue.get(key)
        if not any(r.id == run_id for r in session.runs):
            raise NotFound('Run not found.')
        runs = tuple(replace(r, name=body.name, notes=body.notes) if r.id == run_id else r for r in session.runs)
        return save(ws, replace(session, runs=runs), body.version)

    @app.post('/api/activities/{key}/runs/{run_id}/sources', status_code=201)
    def attach_source(key: str, run_id: str, body: LinkDraft, ws=current):
        return attached(ws, ws.attach, key, run_id, body.asset_id, body.start_frame, body.end_frame, body.version)
