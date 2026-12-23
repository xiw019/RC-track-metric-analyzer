"""Attach a recording to one Run without sharing its mutable analysis outputs."""

from __future__ import annotations

import secrets
import shutil
from dataclasses import asdict
from datetime import date
from pathlib import Path

from ...domain.activity import ActivitySession, Run, SourceLink
from . import media
from .activity_catalogue import ActivityCatalogue, CatalogueUnavailable, Conflict, NotFound, RecordingView
from .recording_store import RecordingStore


class ActivityWorkspace:
    def __init__(self, store: RecordingStore, owner: str):
        self.store = store
        self.owner = owner
        self.home = store.data_root / 'users' / owner
        self.catalogue = ActivityCatalogue(self.home)

    def present(self, records: list[tuple[ActivitySession, int]]) -> list[dict]:
        items = [dict(asdict(session), version=version) for session, version in records]
        runs = [run for item in items for run in item['runs']]
        if not runs:
            return items
        links = [link for run in runs for link in run['sources']]
        timing, views = self.catalogue.run_details([item['id'] for item in items], [link['id'] for link in links])
        for run in runs:
            if run['id'] in timing:
                run['timing'] = True
        if links:
            self._present_recordings(links, views)
        return items

    def _present_recordings(self, links: list[dict], views: dict[str, RecordingView]) -> None:
        files = self.store.listing(self.owner, names={view.name for view in views.values()})
        for link in links:
            view = views.get(link['id'])
            if view is None or view.asset_id != link['asset_id']:
                raise CatalogueUnavailable('Missing recording view. Check the activity library.')
            link.update(name=view.name, available=view.available(files.get(view.asset_id)),
                        tracked=(self.home / 'studio' / view.id / 'tracks.json').is_file())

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
        first, last = start or 0, frames - 1 if end is None else end
        if not 0 <= first < last < frames:
            raise ValueError('Choose at least two frames inside this recording.')
        # Retries after a lost response must return the same view, including its work.
        for existing in run.sources:
            if existing.asset_id == asset_id:
                bound = self.catalogue.view(existing.id)
                if bound is None:
                    raise CatalogueUnavailable('Missing recording view. Check the activity library.')
                bound_last = bound.last if existing.end_frame is not None else min(bound.last, frames - 1)
                if current is not None and (bound.first, bound_last) == (first, last) and bound.available(path):
                    return session, current
        if current != version:
            raise Conflict('This session changed. Reopen it before attaching a recording.')
        link_id = secrets.token_hex(12)
        link = SourceLink(link_id, asset_id, start_frame=start, end_frame=end)
        updated = session.link_source(run.id, link)
        view = RecordingView(link_id, asset_id, path.name, stat.st_size, stat.st_mtime_ns, first, last)
        folder = self.home / 'studio' / link_id
        folder.mkdir(parents=True)
        try:
            self._copy_setup(view, folder, first == 0 and last == frames - 1)
            if not view.available(path):
                raise Conflict('The recording changed. Reopen it before attaching.')
            return updated, self.catalogue.save(updated, version, view)
        except Exception:
            # This fresh directory has never been exposed by a committed link.
            for child in folder.iterdir():
                child.unlink()
            folder.rmdir()
            raise

    def _copy_setup(self, view: RecordingView, folder: Path, whole: bool) -> None:
        origin = folder.parent / view.asset_id
        # Copy camera setup only. Each Run owns its measurements.
        with self.store.lock:
            for name in ('calibration.json', 'floor.json', 'timing.json', 'lens.json'):
                source = origin / name
                if source.is_file() and not source.is_symlink():
                    (folder / name).write_bytes(source.read_bytes())
        # Projection keys verify the asset, anchors and interval before reuse.
        cache = origin / 'alignment.npz'
        if whole and cache.is_file() and not cache.is_symlink():
            destination = folder / cache.name
            try:
                shutil.copyfile(cache, destination)
            except OSError:
                destination.unlink(missing_ok=True)
