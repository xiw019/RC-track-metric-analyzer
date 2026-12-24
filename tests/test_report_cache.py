from dataclasses import replace
from pathlib import Path
import unittest

from src.domain.activity import SourceLink
from src.web.services.activity_catalogue import RecordingView, RunRecording
from src.web.services.recording_store import Recording, ReportSource
from src.web.services.report_cache import ReportCache


class ReportCacheTests(unittest.TestCase):
    def setUp(self):
        view = RecordingView('link', 'asset', 'Oval.avi', 128, 10, 0, 389)
        binding = RunRecording('session', 'run', SourceLink(view.id, view.asset_id), view)
        self.saved = ReportSource(Path('local'), view.id, binding)
        self.online = Recording(Path('local'), view.id, binding, Path('Oval.avi'))
        self.other = replace(self.saved, owner_root=Path('other'))

    def test_identity_includes_owner_parents_and_report_kind(self):
        cache = ReportCache()
        cache.put(self.saved, (1,), b'saved')
        cache.put(self.online, (1,), b'online')
        self.assertEqual(cache.get(replace(self.saved), (1,)), b'saved')
        self.assertEqual(cache.get(self.online, (1,)), b'online')
        self.assertIsNone(cache.get(self.other, (1,)))
        for parent in ('session_id', 'run_id'):
            moved = replace(self.saved.source, **{parent: 'different'})
            self.assertIsNone(cache.get(replace(self.saved, source=moved), (1,)))
        self.assertIsNone(ReportCache().get(self.saved, (1,)))

    def test_replacement_reclaims_bytes_and_forgets_previous_revision(self):
        cache = ReportCache(max_bytes=6)
        cache.put(self.saved, (1,), b'first')
        cache.put(self.saved, (2,), b'new')
        cache.put(self.online, (2,), b'abc')
        self.assertIsNone(cache.get(self.saved, (1,)))
        self.assertEqual(cache.get(self.saved, (2,)), b'new')
        cache.put(self.saved, (3,), b'too big')
        self.assertIsNone(cache.get(self.saved, (2,)))
        self.assertIsNone(cache.get(self.saved, (3,)))
        self.assertEqual(cache.get(self.online, (2,)), b'abc')

    def test_only_an_exact_hit_promotes_an_entry(self):
        cache = ReportCache(max_entries=2)
        cache.put(self.saved, (1,), b'a')
        cache.put(self.online, (1,), b'b')
        self.assertEqual(cache.get(self.saved, (1,)), b'a')
        self.assertIsNone(cache.get(self.online, (2,)))
        cache.put(self.other, (1,), b'c')
        self.assertIsNone(cache.get(self.online, (1,)))
        self.assertEqual(cache.get(self.saved, (1,)), b'a')
        self.assertEqual(cache.get(self.other, (1,)), b'c')

    def test_one_report_can_displace_several_to_fit_the_byte_limit(self):
        cache = ReportCache(max_bytes=5)
        cache.put(self.saved, (1,), b'aa')
        cache.put(self.online, (1,), b'bb')
        cache.put(self.other, (1,), b'cccc')
        self.assertIsNone(cache.get(self.saved, (1,)))
        self.assertIsNone(cache.get(self.online, (1,)))
        self.assertEqual(cache.get(self.other, (1,)), b'cccc')
