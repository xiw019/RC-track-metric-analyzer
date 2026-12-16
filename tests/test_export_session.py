"""Check the offline exporter against the Studio catalogue."""
import json
import unittest
from unittest.mock import patch

from export_session import select_clip


class ExportSelectionTests(unittest.TestCase):
    def fetch(self, path):
        if path == "/api/activities":
            source = dict(name="12345678_oval.mov", asset_id="asset", tracked=True, available=True)
            return json.dumps([dict(runs=[
                dict(sources=[dict(source, id="missing", available=False), dict(source, id="new", tracked=False)]),
                dict(sources=[dict(source, id="first"), dict(source, id="second")]),
            ])])
        self.assertIn(path, ("/api/videos/first", "/api/videos/second"))
        return json.dumps(dict(id=path.split("/")[-1], tracked=True))

    def test_export_resolves_available_run_sources(self):
        with patch("export_session.get", self.fetch):
            self.assertEqual(select_clip(None)["id"], "first")
            self.assertEqual(select_clip("second")["id"], "second")
            with self.assertRaisesRegex(SystemExit, "No available"):
                select_clip("missing")

    def test_shared_media_requires_an_explicit_source(self):
        with patch("export_session.get", self.fetch):
            for key in ("oval.mov", "asset", "12345678_oval.mov"):
                with self.assertRaisesRegex(SystemExit, "first, second"):
                    select_clip(key)
