"""Examples of an activity independent of the recording library."""

from dataclasses import replace
from datetime import date
import unittest

from src.domain.activity import ActivitySession, Event, Run, SourceLink


def source(key, asset, **bounds):
    return SourceLink(key, asset, asset + ".mp4", 1, 1, 900, **bounds)


class ActivityTests(unittest.TestCase):
    def setUp(self):
        self.session = ActivitySession("visit", "Thursday Practice", date(2026, 12, 17))

    def test_empty_activity_can_join_and_leave_an_event(self):
        self.assertEqual(self.session.runs, ())
        self.assertFalse(hasattr(self.session, "lap_count"))
        self.assertIsNone(self.session.track_revision_id)
        self.assertIsNone(self.session.event_id)
        event = Event("club", "Club race")
        practice = replace(self.session, event_id=event.id)
        race = ActivitySession("final", "Final", practice.date, kind="race", event_id=event.id)
        self.assertEqual(practice.event_id, race.event_id)
        self.assertNotEqual(practice.id, race.id)
        self.assertEqual(replace(practice, event_id=None), self.session)

    def test_three_outings_keep_identity_on_rename_and_reorder(self):
        session = replace(self.session, track_name="A Track", track_revision_id="map1")
        for run_id, asset in (("one", "a"), ("two", "b"), ("three", "c")):
            session = session.add_run(Run(run_id, "Practice")).link_source(run_id, source(run_id, asset))
        renamed = replace(session, name="Thursday at A Track")
        ordered = renamed.reorder_runs(("three", "one", "two"))
        self.assertEqual(ordered.id, session.id)
        self.assertEqual(ordered.track_revision_id, "map1")
        self.assertEqual([r.id for r in session.runs], ["one", "two", "three"])
        self.assertEqual([r.sources[0].asset_id for r in ordered.runs], ["c", "a", "b"])
        self.assertIs(ordered.runs[0], session.runs[2])
        self.assertEqual(replace(ordered.runs[0], name="Suspension").id, "three")
        for ids in (("one",), ("one", "two", "two"), ("one", "two", "missing")):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                session.reorder_runs(ids)

    def test_split_recording_uses_inclusive_source_bounds(self):
        first = source("first", "A", start_frame=100, end_frame=399)
        second = source("second", "A", start_frame=400, end_frame=899)
        session = self.session.add_run(Run("1", "First", sources=(first,)))
        session = session.add_run(Run("2", "Second", sources=(second,)))
        self.assertEqual([(link.start_frame, link.end_frame) for run in session.runs for link in run.sources],
                         [(100, 399), (400, 899)])

    def test_second_camera_adds_no_runs_or_laps(self):
        run = Run("one", "Practice").link_source(source("front", "A"))
        session = self.session.add_run(run)
        linked = session.link_source("one", source("side", "B"))
        self.assertEqual(len(linked.runs), 1)
        self.assertEqual(len(linked.runs[0].sources), 2)
        self.assertEqual(len(session.runs[0].sources), 1)
        self.assertFalse(hasattr(linked.runs[0], "participants"))

    def test_bounds_select_at_least_two_frames_of_the_recording(self):
        for options in (
            dict(start_frame=2, end_frame=1), dict(start_frame=-1), dict(end_frame=1.2),
            dict(start_frame=True), dict(start_frame=0, end_frame=0), dict(start_frame=899), dict(end_frame=900),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                source("view", "A", **options)
        whole, part = source("view", "A"), source("view", "A", start_frame=0, end_frame=1)
        self.assertEqual((whole.first, whole.last), (0, 899))
        self.assertEqual((part.first, part.last), (0, 1))

    def test_reject_missing_or_duplicate_identity(self):
        link = source("view", "A")
        run = Run("one", "Practice", sources=(link,))
        with self.assertRaises(ValueError):
            replace(self.session, event_id=" ")
        with self.assertRaises(ValueError):
            self.session.link_source("absent", link)
        with self.assertRaises(ValueError):
            self.session.add_run(run).add_run(run)
        with self.assertRaises(ValueError):
            run.link_source(link)
        with self.assertRaises(ValueError):
            self.session.add_run(run).add_run(replace(run, id="another"))
