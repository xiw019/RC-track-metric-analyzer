"""Request validation shared by recording, timing and tracking routes."""
from __future__ import annotations

import math
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..core.drivable import DriveMask


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=20)
    password: str = Field(min_length=1, max_length=256)

class CarName(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=40, pattern=r'^[^\x00-\x1f\x7f]+$')


class RecordingFolder(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    name: str = Field(max_length=60, pattern=r'^[^\x00-\x1f\x7f/\\]*$')


class Car(CarName):
    id: int = Field(ge=1, le=99)
    bbox: tuple[float, float, float, float]

class AnalysisOptions(BaseModel):
    device: Literal["auto", "cpu", "cuda"] = "auto"
    rf_detr: bool = True
    bidirectional: bool = True


class TrackRequest(AnalysisOptions):
    frame: int = Field(ge=0, strict=True)
    # Inclusive source frame numbers keep playback and exported times in sync.
    end_frame: int | None = Field(default=None, ge=1, strict=True)
    cars: list[Car] = Field(min_length=1, max_length=6)
    rf_detr: bool = False
    keep_prefix: bool = False
    learn_appearance: bool = True

class OverheadLine(BaseModel):
    """Endpoints in floor metres, independent of the current map crop."""
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid')
    plane_key: str = Field(pattern='^[0-9a-f]{24}$')
    finish: list[tuple[float, float]] = Field(max_length=2)


class TimingLine(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    finish: list[tuple[float, float]] = Field(max_length=2)
    finish_reference: int = Field(default=0, ge=0)

    def validate_line(self, meta):
        if self.finish_reference >= meta['frames']:
            raise HTTPException(422, 'The finish frame is outside the video range.')
        if len(self.finish) not in (0, 2):
            raise HTTPException(422, 'A finish line needs two endpoints.')
        if any(not (0 <= x < meta['width'] and 0 <= y < meta['height']) for x, y in self.finish):
            raise HTTPException(422, 'Points must be inside the video.')
        if self.finish and math.dist(*self.finish) < 2:
            raise HTTPException(422, 'Finish line endpoints must be distinct.')


class Calibration(TimingLine):
    points: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    width: float = Field(gt=0, le=1000)
    height: float = Field(gt=0, le=1000)
    finish: list[tuple[float, float]] = Field(default_factory=list, max_length=2)
    reference: int = Field(default=0, ge=0)
    use_grid: bool = True
    drive_mask: DriveMask | None = None
    # True once automatic detection has run for this projection, or the driver
    # saved or cleared the limits. Calibrations from before 0.4.5 are detected once.
    limits_checked: bool = False
    tile_points: list[tuple[float,float,int,int]] | None = Field(default=None, min_length=12, max_length=96)
