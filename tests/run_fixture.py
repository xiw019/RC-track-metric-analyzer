"""Small owned Run fixtures for API tests that do not exercise editor conflicts."""

from datetime import date
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.web.schemas import Calibration, TimingLine
from src.web.services.activity_catalogue import ActivityCatalogue
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.recording_store import RecordingStore
from src.web.services.result_service import ResultService


def saved_source(store, link):
    """The link as the services see it: with its media when available, else its saved evidence."""
    return store._resolve(link) or store.bound_report(store.catalogue.recording(link))


def publish_tracks(store, link, tracks):
    """Commit samples as the link's analysis through the worker's publication path, even offline."""
    return ResultService(store).publish(saved_source(store, link), tracks)


def save_setup(store, link, **documents):
    """Commit calibration, timing or lens documents at the current revision, as the setup routes do."""
    models = dict(calibration=Calibration, timing=TimingLine)
    for name, value in documents.items():
        if name in models and isinstance(value, dict):
            documents[name] = models[name](**value)
    source = saved_source(store, link)
    return ResultService(store).save_setup(source, source.setup().version, **documents)


# The local-only API accepts requests from this computer alone.
LOCAL = dict(base_url='http://127.0.0.1', client=('127.0.0.1', 5000))


def stub_link(store, frames=100):
    """Attach the only file in an isolated library, substituting only its decoder."""
    asset, = store.listing()
    workspace = ActivityWorkspace(store)
    with patch('src.web.services.media.video_metadata', return_value={'frames': frames}):
        session, _ = workspace.import_session('Practice', date.today(), asset)
    return session.runs[0].sources[0].id


class RunClient(TestClient):
    """Import real sources and pin the current versions for edits and projection previews.

    Tests for missing/stale versions use TestClient directly, without this convenience.
    """

    def __init__(self, app, root, **kwargs):
        super().__init__(app, **{**LOCAL, **kwargs})
        self.store = RecordingStore(root)
        self.links = {}

    def import_run(self, asset=None):
        if asset is None:
            video, = self.get('/api/videos').raise_for_status().json()
            asset = video['id']
        session = self.post('/api/activities/import', json=dict(
            name='Practice', date='2026-12-17', asset_id=asset)).raise_for_status().json()
        link = session['runs'][0]['sources'][0]['id']
        self.links[link] = self.store.recording(link)
        return link

    def request(self, method, url, **kwargs):
        preview = method == 'GET' and url.partition('?')[0].endswith(('/limits', '/overhead'))
        if (preview or method in ('POST', 'PUT', 'PATCH', 'DELETE')) and url.startswith('/api/videos/'):
            recording = self.links.get(url.split('/')[3])
            if recording:
                kwargs['headers'] = {'X-RC-Setup': recording.setup().version,
                                     'X-RC-Tracks': recording.tracks_version(), **(kwargs.get('headers') or {})}
        return super().request(method, url, **kwargs)
