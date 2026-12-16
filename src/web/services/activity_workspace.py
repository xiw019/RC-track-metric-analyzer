"""Attach a recording to one Run without sharing its mutable analysis outputs."""

from __future__ import annotations

import json
import secrets
import shutil
from dataclasses import asdict
from pathlib import Path

from ...domain.activity import ActivitySession, SourceLink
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
        if not records:
            return []
        views = self.catalogue.views()
        files = self.store.listing(self.owner)
        items = []
        for session, version in records:
            item = dict(asdict(session), version=version)
            for run in item['runs']:
                for link in run['sources']:
                    view = views.get(link['id'])
                    if view is None or view.asset_id != link['asset_id']:
                        raise CatalogueUnavailable('Missing recording view. Check the activity library.')
                    link.update(name=view.name, available=view.available(files.get(view.asset_id)),
                                tracked=(self.home / 'studio' / view.id / 'tracks.json').is_file())
            items.append(item)
        return items

    def attach(self, key: str, run_id: str, asset_id: str, start: int | None, end: int | None,
               version: int) -> tuple[ActivitySession, int]:
        session, current = self.catalogue.get(key)
        run = next((r for r in session.runs if r.id == run_id), None)
        if run is None:
            raise NotFound('Run not found.')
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
                if (bound.first, bound.last) == (first, last) and bound.available(path):
                    return session, current
        if current != version:
            raise Conflict('This session changed. Reopen it before attaching a recording.')
        link_id = secrets.token_hex(12)
        link = SourceLink(link_id, asset_id, start_frame=start, end_frame=end)
        updated = session.link_source(run_id, link)
        view = RecordingView(link_id, asset_id, path.name, stat.st_size, stat.st_mtime_ns, first, last)
        folder = self.home / 'studio' / link_id
        folder.mkdir(parents=True)
        try:
            self._seed(view, folder)
            if not view.available(path):
                raise Conflict('The recording changed. Reopen it before attaching.')
            return updated, self.catalogue.save(updated, version, view)
        except Exception:
            # This fresh directory has never been exposed by a committed link.
            for child in folder.iterdir():
                child.unlink()
            folder.rmdir()
            raise

    def _seed(self, view: RecordingView, folder: Path) -> None:
        origin = folder.parent / view.asset_id
        # Take the small configuration snapshot under the existing writer lock.
        # Open tracks by name once. Publication replaces a complete file atomically.
        with self.store.lock:
            for name in ('calibration.json', 'floor.json', 'timing.json', 'lens.json'):
                source = origin / name
                if source.is_file() and not source.is_symlink():
                    (folder / name).write_bytes(source.read_bytes())
            tracks = origin / 'tracks.json'
            if not tracks.is_file() or tracks.is_symlink():
                return
            data = tracks.read_bytes()
        try:
            result = json.loads(data)
            first, last = media.tracked_range(result)
            result['video']['id'] = view.id
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError('Unreadable tracking data.') from exc
        if view.first <= first <= last <= view.last:
            self.store.atomic_json(folder / 'tracks.json', result)
            # The projection reader checks the source, anchors and interval before reuse.
            # Copy a private cache so recalibrating either view cannot affect the other.
            cache = origin / 'alignment.npz'
            if cache.is_file() and not cache.is_symlink():
                destination = folder / cache.name
                try:
                    shutil.copyfile(cache, destination)
                except OSError:
                    destination.unlink(missing_ok=True)
