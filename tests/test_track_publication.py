"""Fault injection at the file boundaries of track publication."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.web.services.recording_store import RecordingStore
from run_fixture import stub_link
from src.web.services.track_publication import publish_tracks


class Interrupted(BaseException):
    """Stop immediately without executing the ordinary exception handler."""


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        store = RecordingStore(self.root)
        (store.videos_dir('driver') / 'race.avi').touch()
        video_id = stub_link(store, 'driver')
        self.current = store.artifact('driver', video_id, 'tracks.json')
        self.previous = self.current.with_name('previous.json')
        self.stage = self.current.with_name('.tracks.pending')
        self.first = b'{"frame":1}'
        self.second = b'{"frame":2}'
        self.current.write_bytes(self.second)
        self.previous.write_bytes(self.first)

    def assert_originals(self):
        self.assertEqual(self.current.read_bytes(), self.second)
        self.assertEqual(self.previous.read_bytes(), self.first)
        self.assertFalse(self.stage.exists())

    def test_validation_and_failed_staging_leave_both_files_intact(self):
        with self.assertRaises(ValueError):
            publish_tracks(self.current, {'frame': float('nan')})
        self.assert_originals()

        def partial_copy(source, target):
            target.write_bytes(b'{')
            raise OSError('Disk full')

        with patch('src.web.services.track_publication.shutil.copyfile', partial_copy):
            with self.assertRaisesRegex(OSError, 'Disk full'):
                publish_tracks(self.current, {'frame': 3})
        self.assert_originals()

    def test_failure_at_each_rename_preserves_both_files(self):
        original = Path.replace
        for destination in (self.previous, self.current):
            def fail(source, target):
                if target == destination:
                    raise PermissionError('Busy')
                return original(source, target)

            with self.subTest(destination=destination), patch.object(Path, 'replace', fail):
                with self.assertRaisesRegex(PermissionError, 'Busy'):
                    publish_tracks(self.current, {'frame': 3})
                self.assert_originals()

    def test_first_publication_failure_and_retry_do_not_invent_a_backup(self):
        self.current.unlink()
        self.previous.unlink()
        with patch.object(Path, 'replace', side_effect=OSError('Busy')), self.assertRaises(OSError):
            publish_tracks(self.current, {'frame': 1})
        self.assertFalse(self.current.exists())
        self.assertFalse(self.previous.exists())
        self.assertFalse(self.stage.exists())
        publish_tracks(self.current, {'frame': 1})
        self.assertEqual(json.loads(self.current.read_bytes()), {'frame': 1})
        self.assertFalse(self.previous.exists())

    def test_recovery_preserves_an_external_change(self):
        original = Path.replace

        def stop_after_rotation(source, target):
            original(source, target)
            raise Interrupted

        with patch.object(Path, 'replace', stop_after_rotation), self.assertRaises(Interrupted):
            publish_tracks(self.current, {'frame': 3})
        self.previous.write_bytes(b'changed')
        with self.assertLogs('src.web.services.track_publication', level='WARNING'):
            RecordingStore(self.root)
        self.assertEqual(self.previous.read_bytes(), b'changed')
        self.assertEqual((self.stage / 'original').read_bytes(), self.first)
        self.assertEqual(self.current.read_bytes(), self.second)

    def test_restart_before_and_after_commit_with_and_without_prior_backup(self):
        original = Path.replace
        for had_backup in (True, False):
            for destination in (self.previous, self.current):
                with self.subTest(backup=had_backup, destination=destination):
                    self.current.write_bytes(self.second)
                    if had_backup:
                        self.previous.write_bytes(self.first)
                    else:
                        self.previous.unlink(missing_ok=True)

                    def interrupt(source, target):
                        result = original(source, target)
                        if target == destination:
                            raise Interrupted
                        return result

                    with patch.object(Path, 'replace', interrupt), self.assertRaises(Interrupted):
                        publish_tracks(self.current, {'frame': 3})
                    self.assertTrue(self.stage.exists())
                    RecordingStore(self.root)
                    RecordingStore(self.root)
                    self.assertFalse(self.stage.exists())
                    if destination == self.current:
                        self.assertEqual(json.loads(self.current.read_bytes()), {'frame': 3})
                        self.assertEqual(self.previous.read_bytes(), self.second)
                    else:
                        self.assertEqual(self.current.read_bytes(), self.second)
                        if had_backup:
                            self.assertEqual(self.previous.read_bytes(), self.first)
                        else:
                            self.assertFalse(self.previous.exists())

    def test_failed_rollback_keeps_original_for_restart(self):
        original = Path.replace

        def fail(source, target):
            if target == self.current or source.name == 'original':
                raise PermissionError('Busy')
            return original(source, target)

        with patch.object(Path, 'replace', fail):
            with self.assertRaises(PermissionError):
                publish_tracks(self.current, {'frame': 3})
            with self.assertRaises(PermissionError):
                publish_tracks(self.current, {'frame': 4})
        self.assertEqual(self.current.read_bytes(), self.second)
        self.assertEqual((self.stage / 'original').read_bytes(), self.first)
        RecordingStore(self.root)
        self.assert_originals()

    def test_cleanup_failure_after_commit_can_be_retried(self):
        with (
            patch.object(Path, 'rmdir', side_effect=PermissionError('Busy')),
            self.assertLogs('src.web.services.track_publication', level='WARNING'),
        ):
            publish_tracks(self.current, {'frame': 3})
        self.assertTrue(self.stage.exists())
        self.assertEqual(json.loads(self.current.read_bytes()), {'frame': 3})
        self.assertEqual(self.previous.read_bytes(), self.second)
        publish_tracks(self.current, {'frame': 4})
        self.assertFalse(self.stage.exists())
        self.assertEqual(json.loads(self.previous.read_bytes()), {'frame': 3})

    def test_unrecognized_files_block_cleanup_without_being_removed(self):
        self.stage.mkdir()
        custom = self.stage / 'notes.txt'
        custom.write_bytes(b'keep')
        with self.assertLogs('src.web.services.track_publication', level='WARNING'):
            RecordingStore(self.root)
        with self.assertRaises(OSError):
            publish_tracks(self.current, {'frame': 3})
        self.assertEqual(custom.read_bytes(), b'keep')
        self.assertEqual(self.current.read_bytes(), self.second)
        self.assertEqual(self.previous.read_bytes(), self.first)
