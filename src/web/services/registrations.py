"""Check the Session pin and source again after rendering a camera preview."""

import secrets

from fastapi import HTTPException

from ...domain.registration import Landmark, Registration, fit_alignment
from .activity_catalogue import ActivityCatalogue
from .overhead import overhead
from .track_library import TrackLibrary


def _inside(point, bounds):
    return all(min(axis) <= value <= max(axis) for value, axis in zip(point, zip(*bounds)))


class RegistrationService:
    def __init__(self, library: TrackLibrary, owner: str, session: str, revision: str, video: str):
        self.library = library
        self.store = library.store
        self.owner = owner
        self.session = session
        self.revision = revision
        self.video = video

    def _source(self, expected=None):
        catalogue = ActivityCatalogue(self.store.data_root / 'users' / self.owner)
        session, _ = catalogue.get(self.session)
        if session.track_revision_id != self.revision:
            raise HTTPException(409, 'The selected map changed. Reopen the session.')
        if not any(link.id == self.video for run in session.runs for link in run.sources):
            raise HTTPException(404, 'Recording not found.')
        source = self.library.snapshot(self.owner, self.video)
        if source.interval is None:
            raise HTTPException(404, 'Recording not found.')
        if expected and source.source_key != expected:
            raise HTTPException(409, 'The recording changed. Open the view again.')
        return source

    def _view(self, expected=None):
        with self.store.lock:
            source = self._source(expected)
        revision = self.library.revision(self.owner, self.revision)
        if not revision:
            raise HTTPException(404, 'Layout revision not found.')
        bird = overhead(self.store, self.owner, self.video)
        with self.store.lock:
            self._source(source.source_key)
        return source, revision, bird

    def open(self):
        source, _, bird = self._view()
        saved = self.library.latest(self.owner, self.revision, self.video)
        stale = bool(saved and (saved.source_key != source.source_key or saved.plane_key != bird['planeKey']))
        return dict(source_key=source.source_key, bird=bird, stale=stale,
                    previous_id=saved.id if saved else None, saved=None if stale else saved)

    def align(self, source_key: str, plane_key: str, anchors: tuple[Landmark, ...],
              checks: tuple[Landmark, ...], previous_id: str | None, confirm: bool):
        source, revision, bird = self._view(source_key)
        if bird['planeKey'] != plane_key:
            raise HTTPException(409, 'The recording changed. Open the view again.')
        x, y = bird['maskOrigin']
        bounds = ((x, y), (x + bird['width']/bird['ppm'], y + bird['height']/bird['ppm']))
        if any(not _inside(p.local, bounds) or not _inside(p.target, revision.outer)
               for p in anchors + checks):
            raise HTTPException(422, 'Choose points within the camera and map bounds.')
        try:
            alignment = fit_alignment(anchors, checks)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not confirm:
            return alignment
        record = Registration(
            secrets.token_hex(12), self.session, self.revision, self.video, source.asset_id,
            source.interval, source_key, plane_key, bird['reference'], anchors, checks, alignment,
        )
        with self.store.lock:
            self._source(source_key)
            self.library.append_registration(self.owner, record, previous_id)
        return record
