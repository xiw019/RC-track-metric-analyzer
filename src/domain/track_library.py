"""Published floor geometry in metres. The coordinate frame belongs to the revision."""

from dataclasses import dataclass

Point = tuple[float, float]
Ring = tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class TrackRevision:
    """A reviewable outline. Optional tile spacing describes the source, never a scale factor."""

    id: str
    number: int
    outer: Ring
    holes: tuple[Ring, ...] = ()
    tile_size_m: float | None = None
    video_id: str | None = None
    calibration_digest: str | None = None
    source_stamp: tuple[int, int] | None = None
    source_key: str | None = None
    base_revision_id: str | None = None


@dataclass(frozen=True, slots=True)
class TrackLayout:
    id: str
    name: str
    revisions: tuple[TrackRevision, ...] = ()


@dataclass(frozen=True, slots=True)
class DigitalTrack:
    """A venue can host several physical courses."""

    id: str
    name: str
    layouts: tuple[TrackLayout, ...] = ()
