"""Create and publish reusable track layouts independently of playback."""

from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...core.drivable import DriveMask, Point
from ...domain.registration import Alignment, Landmark, Registration
from ...domain.track_library import DigitalTrack
from ..services.activity_workspace import ActivityWorkspace
from ..services.recording_store import RecordingStore
from ..services.registrations import RegistrationService
from ..services.track_library import TrackLibrary
from ..services.track_recognition import TrackRecognition


class TrackName(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    name: str = Field(min_length=1, max_length=100, pattern=r'^[^\x00-\x1f\x7f]+$')


class LayoutDraft(DriveMask):
    tile_size_m: float | None = Field(default=None, gt=0, strict=True)
    video_id: str | None = Field(default=None, pattern='^[a-f0-9]{24}$')

    source_key: str | None = Field(default=None, pattern='^[a-f0-9]{64}$')
    base_revision_id: str | None = Field(default=None, pattern='^[a-f0-9]{24}$')

    @model_validator(mode='after')
    def check_source(self):
        if self.base_revision_id and self.video_id:
            raise ValueError('Choose one revision or recording.')
        if bool(self.source_key) != bool(self.outer and self.video_id) or not (self.outer or self.video_id):
            raise ValueError('Choose either a recording or a manual outline.')
        return self


class MatchDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    token: str = Field(pattern='^[a-f0-9]{64}$')
    action: Literal['remember', 'confirm', 'decline']


class PointPair(BaseModel):
    model_config = ConfigDict(extra='forbid')
    local: Point
    target: Point


class MatchingPoints(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source_key: str = Field(pattern='^[a-f0-9]{64}$')
    plane_key: str = Field(pattern='^[a-f0-9]{24}$')
    previous_id: str | None = Field(pattern='^[a-f0-9]{24}$')
    anchors: list[PointPair] = Field(min_length=3, max_length=32)
    checks: list[PointPair] = Field(min_length=1, max_length=32)

    def fit(self, service: RegistrationService, *, confirm: bool):
        return service.align(self.source_key, self.plane_key,
                             tuple(Landmark(p.local, p.target) for p in self.anchors),
                             tuple(Landmark(p.local, p.target) for p in self.checks),
                             self.previous_id, confirm)


def register_track_library(app: FastAPI, user, store: RecordingStore):
    library = TrackLibrary(store)
    current = Depends(user)

    def registration(session_id: str, revision_id: str, video_id: str, username=current):
        return RegistrationService(library, username, session_id, revision_id, video_id)

    endpoint = '/api/track-library/registrations/{session_id}/{revision_id}/{video_id}'

    @app.get(endpoint)
    def open_registration(service=Depends(registration)):
        return service.open()

    @app.post(endpoint + '/preview')
    def preview_registration(body: MatchingPoints, service=Depends(registration)) -> Alignment:
        return body.fit(service, confirm=False)

    @app.post(endpoint, status_code=201)
    def confirm_registration(body: MatchingPoints, service=Depends(registration)) -> Registration:
        return body.fit(service, confirm=True)

    matches = '/api/track-library/matches/{session_id}/{video_id}'

    @app.get(matches)
    def identify(session_id: str, video_id: str, username=current):
        return TrackRecognition(store, username, session_id, video_id).recording()

    @app.post(matches)
    def review_match(session_id: str, video_id: str, body: MatchDecision, username=current):
        service = TrackRecognition(store, username, session_id, video_id)
        return service.review_recording(body.token, body.action)

    @app.get('/api/track-library/sources')
    def references(username=current):
        sources = ActivityWorkspace(store, username).catalogue.map_sources()
        files = store.listing(username, names={view.name for _, _, view in sources})
        return [dict(id=view.id, session=session, run=run, name=view.name)
                for session, run, view in sources if view.available(files.get(view.asset_id))]

    @app.get('/api/track-library/sources/{video_id}')
    def review(video_id: str, username=current):
        with store.lock:
            source = library.snapshot(username, video_id)
        if not source.mask or not source.mask.outer:
            raise HTTPException(422, 'Set the track limits before publishing this recording.')
        return dict(video_id=video_id, source_key=source.source_key, **source.mask.model_dump())

    @app.get('/api/track-library')
    def tracks(response: Response, username=current) -> list[DigitalTrack]:
        items, version = library.versioned_tracks(username)
        response.headers['X-Tracks-Version'] = version
        response.headers['Cache-Control'] = 'private, no-store'
        return items

    @app.post('/api/track-library', status_code=201)
    def create_track(body: TrackName, username=current) -> DigitalTrack:
        return library.create(username, body.name)

    @app.post('/api/track-library/{track_id}/layouts', status_code=201)
    def add_layout(track_id: str, body: TrackName, username=current) -> DigitalTrack:
        return library.add_layout(username, track_id, body.name)

    @app.post('/api/track-library/{track_id}/layouts/{layout_id}/revisions', status_code=201)
    def publish_revision(track_id: str, layout_id: str, body: LayoutDraft, username=current) -> DigitalTrack:
        return library.publish(username, track_id, layout_id, body,
                               tile_size_m=body.tile_size_m, video_id=body.video_id,
                               source_key=body.source_key, base_revision_id=body.base_revision_id)
