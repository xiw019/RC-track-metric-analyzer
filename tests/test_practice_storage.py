"""Verify catalogue reads and recovery in isolated desktop libraries."""

from contextlib import contextmanager
from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.domain.activity import ActivitySession
from src.web.services.activity_catalogue import NotFound
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore


class PracticeStorageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace = ActivityWorkspace(RecordingStore(self.root), 'local')
        self.catalogue = self.workspace.catalogue
        self.key = 'a' * 24
        self.store = PracticeStore(self.workspace, self.key)
        self.catalogue.save(ActivitySession(self.key, 'Practice', date.today()))

    def test_history_and_corrections_before_first_capture(self):
        self.assertEqual(self.store.history(), [])
        with self.assertRaises(NotFound):
            self.store.assign('missing', 1, None)
        with self.assertRaises(NotFound):
            PracticeStore(self.workspace, 'missing').history()

    def test_history_uses_one_snapshot_and_bounded_queries(self):
        self.store.prepare()
        run, first, number = self.store.admit(None, 0, {}, review=True)
        self.store.resume(first, 2, None)
        self.store.flush(leaving=[first], reason='absent')
        self.store.assign(first, number, number)
        self.store.assign(first, number, None)
        ids = [f'{i:024x}' for i in reversed(range(501))]
        with self.catalogue.transaction(write=True) as db:
            db.executemany("INSERT INTO stints VALUES(?,?,?,3,23,'null','absent')",
                           ((key, run, number) for key in ids))
            db.executemany('INSERT INTO passages VALUES(?,?,?,10)',
                           ((key, lap, 3 + 10 * lap) for key in ids for lap in (2, 1)))
        self.store.prepare()
        transaction = self.catalogue.transaction
        statements = []

        @contextmanager
        def traced():
            with transaction() as db:
                db.set_trace_callback(statements.append)
                yield db

        with patch.object(self.catalogue, 'transaction', side_effect=traced) as opened:
            initial, *rest = self.store.history()
        opened.assert_called_once_with()
        self.assertLessEqual(len(statements), 10)
        self.assertEqual([s['id'] for s in rest], ids)
        self.assertEqual([t['method'] for t in initial['tracks']], ['review', 'resume'])
        self.assertEqual([c['vehicle'] for c in initial['corrections']], [number, number + 1])
        self.assertFalse(initial['review'])
        self.assertFalse(initial['laps'])
        for row in rest:
            self.assertEqual([lap['number'] for lap in row['laps']], [1, 2])
            self.assertEqual(row['tracks'][0]['method'], 'legacy')
            self.assertFalse(row['corrections'])

    def test_trashed_run_cannot_be_assigned(self):
        self.store.prepare()
        run, stint, car = self.store.admit(None, 0, {})
        self.store.flush(leaving=[stint], reason='stopped', run=run)
        session, version = self.catalogue.get(self.key)
        item, _ = self.catalogue.move_to_trash(session, version, 0)
        with self.assertRaises(NotFound):
            self.store.assign(stint, car, None)
        self.assertEqual(self.store.history(), [])
        self.catalogue.restore(item)
        self.assertEqual(self.store.history()[0]['corrections'], [])
