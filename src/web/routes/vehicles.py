"""Name vehicles and assign them to the cars of a Live capture or a recording."""
from __future__ import annotations

from contextlib import nullcontext
from typing import Literal

from fastapi import FastAPI, Query, Response
from pydantic import BaseModel, ConfigDict, Field

from ..schemas import SourceId, VehicleId, VehicleLabel
from ..services.activity_workspace import ActivityWorkspace
from ..services.assignments import LIVE, input_rules
from ..services.recording_store import RecordingStore
from ..services.vehicle_library import VehicleLibrary
from .live import LiveCamera


class VehicleName(BaseModel):
    model_config = ConfigDict(extra='forbid')
    vehicle: VehicleId | None = None
    previous: str = Field('', max_length=60)
    name: VehicleLabel
    cross_session: bool = Field(default=False, strict=True)
    previous_cross_session: bool = Field(default=False, strict=True)
    new_shell: bool = Field(default=False, strict=True)
    previous_shell_revision: int = Field(default=1, gt=0, strict=True)


class Assignment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    car: str = Field(min_length=1, max_length=80)
    revision: int = Field(ge=0, strict=True)
    # None clears the assignment.
    vehicle: VehicleId | Literal['new'] | None
    learn: bool = Field(default=True, strict=True)
    undo: bool = Field(default=False, strict=True)


class AssignmentBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    version: str | None = Field(None, max_length=160)
    changes: list[Assignment] = Field(min_length=1, max_length=500)
    new_name: VehicleLabel | None = None


def register_vehicles(app: FastAPI, store: RecordingStore, camera: LiveCamera):
    vehicles = '/api/activities/{key}/vehicles'

    def library(key):
        return VehicleLibrary(ActivityWorkspace(store), key)

    @app.get(vehicles + '/summary')
    def vehicle_summary(key: str):
        return library(key).summary()

    @app.get(vehicles)
    def read_vehicles(key: str, response: Response, source: SourceId = LIVE):
        response.headers['Cache-Control'] = 'private, no-store'
        return library(key).read(source)

    @app.post(vehicles)
    def name_vehicle(key: str, body: VehicleName):
        with camera.editing_identities():
            session = library(key)
            options = body.model_dump(exclude={'vehicle', 'name', 'previous'}, exclude_unset=True)
            session.save_name(body.vehicle, body.name, body.previous, **options)
        return session.read()

    @app.patch(vehicles)
    def assign_vehicles(key: str, body: AssignmentBatch, source: SourceId = LIVE):
        with camera.editing_identities() if input_rules(source).locked_by_camera else nullcontext():
            return library(key).assign(source, body)

    @app.get(vehicles + '/photos/{stint}')
    def photo(key: str, stint: str):
        data = library(key).photo(stint)
        return Response(data, media_type='image/jpeg', status_code=200 if data else 204,
                        headers={'Cache-Control': 'private, no-store'})

    @app.delete(vehicles + '/photos/{stint}')
    def delete_photo(key: str, stint: str, revision: int = Query(ge=0),
                     shell_revision: int = Query(ge=1)):
        with camera.editing_identities():
            session = library(key)
            session.delete_photo(stint, revision, shell_revision)
        return session.read()
