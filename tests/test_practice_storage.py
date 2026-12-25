"""Verify catalogue reads and recovery in isolated desktop libraries."""

from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from practice_benchmark import exercise
from practice_journal import assign_stint, read_history
from src.domain.activity import ActivitySession
from src.web.services import assignments, catalogue_schema, practice_identity
from src.web.services.activity_catalogue import NotFound
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
from src.web.services.vehicle_library import VehicleLibrary
import timed_run


class PracticeStorageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace = ActivityWorkspace(RecordingStore(self.root))
        self.catalogue = self.workspace.catalogue
        self.key = 'a' * 24
        self.store = PracticeStore(self.workspace, self.key)
        self.catalogue.save(ActivitySession(self.key, 'Practice', date.today()))

    def test_backup_includes_only_complete_laps_during_capture(self):
        result = exercise(1, 2)
        self.assertEqual(result['positions'], 14400)
        self.assertGreaterEqual(result['saved_laps'], 1)

    def test_failed_first_write_rolls_back_the_entire_schema_and_can_retry(self):
        workspace = ActivityWorkspace(RecordingStore(self.workspace.home / 'fresh'))
        catalogue = workspace.catalogue
        session = ActivitySession(self.key, 'Retry', date.today())
        install = catalogue_schema.install

        def fail(db):
            install(db)
            raise RuntimeError('Simulated interruption.')

        with patch.object(catalogue_schema, 'install', fail), self.assertRaises(RuntimeError):
            catalogue.save(session)
        with closing(sqlite3.connect(catalogue.path)) as db:
            self.assertEqual(db.execute('SELECT name FROM sqlite_master').fetchall(), [])
        catalogue.save(session)
        with catalogue.transaction() as db:
            db.execute('SELECT car, revision, vehicle, review, label, undo_to FROM assignments')
            db.execute('SELECT id, name, shared FROM practice_vehicles')
            self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(), [])
        self.assertEqual(read_history(PracticeStore(workspace, self.key)), [])

    def test_prepare_reopens_without_reinstalling_or_backfilling_identity(self):
        self.store.prepare()
        run, stint, _ = timed_run.admit(self.store, None, 0)
        timed_run.finish(self.store, run, 'stopped', leaving=[stint])
        before = read_history(self.store)
        with patch.object(catalogue_schema, 'install', side_effect=AssertionError('Reinstalled journal')):
            self.store.prepare()
        self.assertEqual(read_history(self.store), before)

    def test_history_and_corrections_before_first_capture(self):
        self.assertEqual(read_history(self.store), [])
        with self.assertRaises(NotFound):
            assign_stint(VehicleLibrary(self.workspace, self.key), 'f' * 24, 'new')
        with self.assertRaises(NotFound):
            read_history(PracticeStore(self.workspace, 'missing'))

    def test_history_uses_one_snapshot_and_bounded_queries(self):
        self.store.prepare()
        run, first, number = timed_run.admit(self.store, None, 0, review=True)
        self.store.resume(first, 2)
        self.store.flush(leaving=[first], reason='absent')
        library = VehicleLibrary(self.workspace, self.key)
        vehicle = read_history(self.store)[0]['vehicle_id']
        assign_stint(library, first, vehicle)
        assign_stint(library, first, 'new', 1)
        ids = [f'{i:024x}' for i in reversed(range(501))]
        with self.catalogue.transaction(write=True) as db:
            db.executemany("INSERT INTO stints(id, run, started, seen, profile, reason) VALUES(?,?,3,23,'null','absent')", ((key, run) for key in ids))
            for key in ids:
                assignments.record(db, self.key, key, assignments.Decision(vehicle, review=False))
                practice_identity.add_segment(db, key, 3, 'recall')
            db.executemany('INSERT INTO passages(stint, number, at, duration) VALUES(?,?,?,10)',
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
            initial, *rest = read_history(self.store)
        opened.assert_called_once_with()
        self.assertLessEqual(len(statements), 6)
        self.assertEqual([s['id'] for s in rest], ids)
        self.assertEqual([t['method'] for t in initial['tracks']], ['review', 'resume'])
        self.assertEqual(initial['revision'], 2)
        self.assertNotIn('corrections', initial)
        with transaction() as db:
            audit = db.execute('''SELECT e.number, a.review, a.undo_to FROM assignments a
                JOIN practice_entries e ON e.vehicle_id=a.vehicle WHERE car=? ORDER BY revision''', (first,))
            self.assertEqual([tuple(row) for row in audit], [(number, 1, None), (number, 0, 0), (number + 1, 0, 1)])
        self.assertFalse(initial['review'])
        self.assertFalse(initial['laps'])
        for row in rest:
            self.assertEqual([lap['number'] for lap in row['laps']], [1, 2])
            self.assertEqual(row['tracks'][0]['method'], 'recall')
            self.assertEqual(row['revision'], 0)

    def test_trashed_run_cannot_be_assigned(self):
        self.store.prepare()
        run, stint, car = timed_run.admit(self.store, None, 0)
        timed_run.finish(self.store, run, 'stopped', leaving=[stint])
        session, version = self.catalogue.get(self.key)
        item, _ = self.catalogue.move_to_trash(session, version, 0)
        with self.assertRaises(NotFound):
            assign_stint(VehicleLibrary(self.workspace, self.key), stint, 'new')
        self.assertEqual(read_history(self.store), [])
        self.catalogue.restore(item)
        self.assertEqual(read_history(self.store)[0]['revision'], 0)
