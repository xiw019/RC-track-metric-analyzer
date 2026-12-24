"""Small owned Run fixtures for API tests that do not exercise editor conflicts."""

from datetime import date
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.recording_store import RecordingStore


def stub_link(store, owner, frames=100):
    """Attach the only file in an isolated library, substituting only its decoder."""
    asset, = store.listing(owner)
    workspace = ActivityWorkspace(store, owner)
    with patch('src.web.services.media.video_metadata', return_value={'frames': frames}):
        session, _ = workspace.import_session('Practice', date.today(), asset)
    return session.runs[0].sources[0].id


class RunClient(TestClient):
    """Import real sources and pin the current versions for edits and projection previews.

    Tests for missing/stale versions use TestClient directly, without this convenience.
    """

    def __init__(self, app, root, **kwargs):
        super().__init__(app, **kwargs)
        self.store = RecordingStore(root)
        self.links = {}

    def import_run(self, asset=None):
        if asset is None:
            video, = self.get('/api/videos').raise_for_status().json()
            asset = video['id']
        session = self.post('/api/activities/import', json=dict(
            name='Practice', date='2026-12-17', asset_id=asset)).raise_for_status().json()
        link = session['runs'][0]['sources'][0]['id']
        owner = self.get('/api/me').raise_for_status().json()['username']
        self.links[link] = self.store.recording(owner, link)
        return link

    def request(self, method, url, **kwargs):
        preview = method == 'GET' and url.partition('?')[0].endswith(('/limits', '/overhead'))
        if (preview or method in ('POST', 'PUT', 'PATCH', 'DELETE')) and url.startswith('/api/videos/'):
            recording = self.links.get(url.split('/')[3])
            if recording:
                kwargs['headers'] = {'X-RC-Setup': recording.setup_version(),
                                     'X-RC-Tracks': recording.tracks_version(), **(kwargs.get('headers') or {})}
        return super().request(method, url, **kwargs)
