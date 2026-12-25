"""Attach a recording to one Run without sharing its mutable analysis outputs."""

from __future__ import annotations

import secrets
from datetime import date
from pathlib import Path

from ...domain.activity import ActivitySession, Run, SourceLink
from . import media
from .activity_catalogue import ActivityCatalogue, CatalogueUnavailable, Conflict, NotFound, RunRecording
from .recording_store import RecordingStore


class ActivityWorkspace:
    def __init__(self, store: RecordingStore, owner: str):
        self.store = store
        self.owner = owner
        self.home = store.data_root / 'users' / owner
        self.catalogue = ActivityCatalogue(self.home)

    def clip_path(self, name) -> Path:
        if Path(name).name != name:
            raise ValueError('Invalid clip name.')
        return self.store.videos_dir(self.owner) / name

    def read(self, key=None, *, index=False) -> list[dict]:
        summaries, records, *details = self.catalogue.snapshot(key, index=index)
        items = self._present(records, *details)
        if not index:
            return items
        for item in items:
            summaries[item['id']]['runs'] = item['runs']
        return list(summaries.values())

    def present(self, records: list[tuple[ActivitySession, int]]) -> list[dict]:
        with self.catalogue.transaction() as db:
            details = self.catalogue.run_details(db, records)
        return self._present(records, *details)

    def _present(self, records, timing, sources, tracked):
        names = {source.link.name for source in sources.values()}
        files = self.store.listing(self.owner, names=names) if names else {}

        def present_run(session_id: str, run: Run) -> dict:
            links = tuple(self._present_link(session_id, run.id, link, sources.get(link.id), files, tracked)
                          for link in run.sources)
            return dict(id=run.id, name=run.name, notes=run.notes, sources=links,
                        **timing.get((session_id, run.id), {}))

        # Build the public shape once. Never copy the whole tree and reconstruct links to check ownership.
        return [dict(id=s.id, name=s.name, date=s.date, kind=s.kind, event_id=s.event_id, track_name=s.track_name,
                     notes=s.notes, runs=tuple(present_run(s.id, run) for run in s.runs),
                     track_revision_id=s.track_revision_id, version=version) for s, version in records]

    def _present_link(self, session_id: str, run_id: str, link: SourceLink,
                      source: RunRecording | None, files: dict[str, Path], tracked: set[str]) -> dict:
        if not source or (source.session_id, source.run_id, source.link) != (session_id, run_id, link):
            raise CatalogueUnavailable('Missing recording view. Check the activity library.')
        return dict(source.camera(), available=link.available(files.get(link.asset_id)),
                    tracked=link.id in tracked)

    def import_session(self, name: str, day: date, asset_id: str) -> tuple[ActivitySession, int]:
        session = ActivitySession(secrets.token_hex(12), name, day)
        run = Run(secrets.token_hex(12), session.next_run_name())
        return self._attach(session.add_run(run), run, asset_id, None, None, None)

    def import_run(self, key: str, asset_id: str, version: int) -> tuple[ActivitySession, int]:
        session, current = self.catalogue.get(key)
        run = Run(secrets.token_hex(12), session.next_run_name())
        # Only the complete Session with its new source reaches the catalogue.
        return self._attach(session.add_run(run), run, asset_id, None, None, version, current)

    def attach(self, key: str, run_id: str, asset_id: str, start: int | None, end: int | None,
               version: int) -> tuple[ActivitySession, int]:
        session, current = self.catalogue.get(key)
        run = next((r for r in session.runs if r.id == run_id), None)
        if run is None:
            raise NotFound('Run not found.')
        return self._attach(session, run, asset_id, start, end, version, current)

    def _attach(self, session: ActivitySession, run: Run, asset_id: str, start: int | None,
                end: int | None, version: int | None, current: int | None = None) -> tuple[ActivitySession, int]:
        path = self.store.listing(self.owner).get(asset_id)
        if path is None:
            raise NotFound('Recording not found.')
        stat = path.stat()
        frames = media.video_metadata(path)['frames']
        link = SourceLink(secrets.token_hex(12), asset_id, path.name, stat.st_size, stat.st_mtime_ns, frames, start, end)
        # Retries after a lost response must return the same view, including its work.
        for existing in run.sources:
            if (current is not None and existing.asset_id == asset_id and existing.available(path)
                    and (existing.first, min(existing.last, frames - 1)) == (link.first, link.last)):
                return session, current
        if current != version:
            raise Conflict('This session changed. Reopen it before attaching a recording.')
        updated = session.link_source(run.id, link)
        # Asset IDs identify filenames. Only a SourceLink owns setup and derived files.
        folder = self.home / 'studio' / link.id
        folder.mkdir(parents=True)
        try:
            if not link.available(path):
                raise Conflict('The recording changed. Reopen it before attaching.')
            return updated, self.catalogue.save(updated, version)
        except Exception:
            # This fresh directory has never been exposed by a committed link.
            folder.rmdir()
            raise
