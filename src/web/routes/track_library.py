"""Create and publish reusable track layouts independently of playback."""

from fastapi import Depends, FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...core.drivable import DriveMask
from ...domain.track_library import DigitalTrack
from ..services.recording_store import RecordingStore
from ..services.track_library import TrackLibrary


class TrackName(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    name: str = Field(min_length=1, max_length=100, pattern=r'^[^\x00-\x1f\x7f]+$')


class LayoutDraft(DriveMask):
    tile_size_m: float | None = Field(default=None, gt=0, strict=True)
    video_id: str | None = Field(default=None, pattern='^[a-f0-9]{24}$')

    @model_validator(mode='after')
    def check_source(self):
        if bool(self.outer) == bool(self.video_id):
            raise ValueError('Choose either a recording or a manual outline.')
        return self


def register_track_library(app: FastAPI, user, store: RecordingStore):
    library = TrackLibrary(store)
    current = Depends(user)

    @app.get('/api/track-library')
    def tracks(username=current) -> list[DigitalTrack]:
        return library.list_tracks(username)

    @app.post('/api/track-library', status_code=201)
    def create_track(body: TrackName, username=current) -> DigitalTrack:
        return library.create(username, body.name)

    @app.post('/api/track-library/{track_id}/layouts', status_code=201)
    def add_layout(track_id: str, body: TrackName, username=current) -> DigitalTrack:
        return library.add_layout(username, track_id, body.name)

    @app.post('/api/track-library/{track_id}/layouts/{layout_id}/revisions', status_code=201)
    def publish_revision(track_id: str, layout_id: str, body: LayoutDraft, username=current) -> DigitalTrack:
        return library.publish(username, track_id, layout_id, body,
                               tile_size_m=body.tile_size_m, video_id=body.video_id)
