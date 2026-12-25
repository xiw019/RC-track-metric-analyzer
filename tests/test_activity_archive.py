"""Archive markers hide a Run tree without copying or destroying its evidence."""

from dataclasses import replace
from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.domain.activity import ActivitySession, Run
from src.web.services.activity_catalogue import Conflict, NotFound, bound_recordings
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
import timed_run


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ws = ActivityWorkspace(RecordingStore(root), 'local')
        self.catalogue = self.ws.catalogue
        self.key = 'a' * 24
        runs = tuple(Run(str(i) * 24, f'Run {i}') for i in range(1, 5))
        self.original = ActivitySession(self.key, 'Morning', date(2026, 12, 23), runs=runs)
        self.catalogue.save(self.original)

    def hide(self, position):
        entry, _ = self.catalogue.move_to_trash(*self.catalogue.get(self.key), position)
        return entry

    def test_saving_an_incomplete_run_rolls_back_the_session_and_media_binding(self):
        path = self.ws.store.videos_dir('local') / 'race.avi'
        path.touch()
        run = self.original.runs[0]
        with patch('src.web.services.media.video_metadata', return_value={'frames': 120}):
            session, version = self.ws.attach(self.key, run.id, self.ws.store.asset_id(path.name), 5, 20, 1)
        link = session.runs[0].sources[0].id
        binding = self.catalogue.recording(link)
        self.assertIsNotNone(binding)
        with self.assertRaisesRegex(ValueError, 'detach'):
            self.catalogue.save(replace(self.original, name='Incomplete'), version)
        self.assertEqual(self.catalogue.get(self.key), (session, version))
        self.assertEqual(self.catalogue.recording(link), binding)

    def test_nested_archive_keeps_the_same_rows_and_blocks_all_parent_operations(self):
        path = self.ws.store.videos_dir('local') / 'race.avi'
        path.touch()
        with patch('src.web.services.media.video_metadata', return_value={'frames': 120}):
            for i, run in enumerate(self.original.runs[:2]):
                session, version = self.ws.attach(self.key, run.id, self.ws.store.asset_id(path.name),
                                                  None, None, i + 1)
        first, second = (run.sources[0].id for run in session.runs[:2])

        def bindings():
            with self.catalogue.transaction() as db:
                return bound_recordings(db, [first, second])

        saved = bindings()
        self.assertEqual(set(saved), {first, second})
        with self.catalogue.transaction(write=True) as db:
            for table in ('runs', 'run_sources', 'recording_views'):
                for event in ('INSERT', 'UPDATE', 'DELETE'):
                    db.execute(f"""CREATE TRIGGER guard_{table}_{event} BEFORE {event} ON {table}
                        BEGIN SELECT RAISE(ABORT, 'Archive must keep rows intact'); END""")
        child = self.hide(0)
        self.assertEqual(bindings(), {second: saved[second]})
        visible, current = self.catalogue.get(self.key)
        self.assertEqual(current, version + 1)
        parent = self.hide(None)
        self.assertEqual(self.catalogue.activities(), [])
        self.assertEqual(bindings(), {})
        self.assertEqual([item['run_count'] for item in self.catalogue.trash_items()], [3, 1])
        with self.assertRaises(Conflict):
            self.catalogue.restore(child)
        with self.assertRaises(Conflict):
            self.catalogue.save(replace(visible, name='Stale'), current)
        with self.assertRaises(NotFound):
            PracticeStore(self.ws, self.key).prepare()
        with self.assertRaises(NotFound), self.catalogue.transaction(write=True) as db:
            self.catalogue.append_run(db, self.key, Run('5' * 24, 'Unauthorised'))
        self.assertEqual(self.catalogue.restore(parent), (visible, current + 1))
        self.assertIsNone(self.catalogue.recording(first))
        self.assertEqual(self.catalogue.restore(child), (session, current + 2))
        self.assertEqual(bindings(), saved)
        self.assertEqual(self.catalogue.trash_items(), [])
        with self.catalogue.transaction() as db:
            self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(), [])

    def test_reorder_and_append_preserve_archived_slots_when_restored_out_of_order(self):
        first, second, third, fourth = self.original.runs
        hidden_first, hidden_second = self.hide(0), self.hide(0)
        current, version = self.catalogue.get(self.key)
        fifth = Run('5' * 24, 'New')
        self.catalogue.save(replace(current, runs=(fourth, third, fifth)), version)
        journal = PracticeStore(self.ws, self.key)
        journal.prepare()
        live, _, _ = timed_run.admit(journal, None, 0)
        self.catalogue.restore(hidden_first)
        result, _ = self.catalogue.restore(hidden_second)
        self.assertEqual(result.runs[:-1], (first, second, fourth, third, fifth))
        self.assertEqual(result.runs[-1].id, live)

    def test_new_library_leaves_the_snapshot_catalogue_untouched(self):
        ws = ActivityWorkspace(self.ws.store, 'old')
        ws.home.mkdir()
        previous = [ws.home / name for name in (
            'activities.sqlite3', 'run-library.sqlite3', 'run-library-v2.sqlite3', 'run-library-v3.sqlite3')]
        for old in previous:
            old.write_bytes(b'old catalogue')
        self.assertEqual(ws.catalogue.activities(), [])
        ws.catalogue.save(self.original)
        self.assertEqual(ws.catalogue.activities(), [(self.original, 1)])
        for old in previous:
            self.assertEqual(old.read_bytes(), b'old catalogue')
