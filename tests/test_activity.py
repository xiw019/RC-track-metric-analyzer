"""Examples of an activity independent of the recording library."""

from dataclasses import replace
from datetime import date
import unittest

from src.domain.activity import ActivitySession, Event, Participant, Run, SourceLink
from src.domain.race import Lap


class ActivityTests(unittest.TestCase):
    def setUp(self):
        self.session = ActivitySession("visit", "Thursday Practice", date(2026, 12, 17))

    def test_empty_activity_can_join_and_leave_an_event(self):
        self.assertEqual(self.session.runs, ())
        self.assertEqual(self.session.lap_count, 0)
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
            session = session.add_run(Run(run_id, "Practice")).link_source(run_id, SourceLink(run_id, asset))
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
        first = SourceLink("first", "A", start_frame=100, end_frame=399)
        second = SourceLink("second", "A", start_frame=400, end_frame=899)
        lap = Lap(1, 8.301, start_frame=420, end_frame=800)
        participant = Participant("car", "Red", (lap,))
        session = self.session.add_run(Run("1", "First", sources=(first,)))
        session = session.add_run(Run("2", "Second", sources=(second,), participants=(participant,)))
        self.assertTrue(first.contains_frame(100))
        self.assertTrue(first.contains_frame(399))
        self.assertFalse(first.contains_frame(400))
        self.assertTrue(second.contains_frame(400))
        self.assertTrue(second.contains_frame(899))
        self.assertFalse(second.contains_frame(900))
        self.assertEqual(session.runs[1].participants[0].laps[0].start_frame, 420)
        self.assertEqual(session.lap_count, 1)

    def test_two_clips_for_one_outing_preserve_unknown_sync(self):
        a = SourceLink("a", "first", offset_s=0)
        b = SourceLink("b", "second")
        run = Run("run", "Practice").link_source(a).link_source(b)
        self.assertEqual(run.sources, (a, b))
        self.assertEqual(a.run_time_s(5.125), 5.125)
        self.assertIsNone(b.run_time_s(5.125))
        self.assertEqual(replace(b, offset_s=40).run_time_s(5.125), 45.125)
        self.assertEqual(replace(b, offset_s=-3).run_time_s(5.125), 2.125)
        self.assertIsNone(b.offset_s)

    def test_second_camera_adds_no_runs_or_laps(self):
        participants = (Participant("p", "Car", (Lap(1, 10.5),)), Participant("q", "Car", (Lap(1, 12.3),)))
        run = Run("one", "Practice", participants=participants).link_source(SourceLink("front", "A"))
        session = self.session.add_run(run)
        linked = session.link_source("one", SourceLink("side", "B"))
        self.assertEqual(len(linked.runs), 1)
        self.assertEqual(len(linked.runs[0].sources), 2)
        self.assertEqual(len(session.runs[0].sources), 1)
        self.assertEqual(linked.lap_count, 2)
        self.assertEqual(linked.runs[0].participants, participants)
        self.assertEqual(linked.add_run(replace(run, id="two", sources=())).lap_count, 4)

    def test_timing_without_video(self):
        timing = SourceLink("clock", "log", kind="timing")
        participant = Participant("car", "Red", (Lap(1, 9.123456789),))
        run = Run("run", "Heat", sources=(timing,), participants=(participant,))
        self.assertFalse(timing.contains_frame(0))
        self.assertIsNone(participant.laps[0].start_frame)
        self.assertEqual(run.lap_count, 1)
        self.assertEqual(participant.laps[0].duration_s, 9.123456789)

    def test_invalid_intervals_and_clocks(self):
        for options in (
            dict(start_frame=2, end_frame=1), dict(start_frame=-1), dict(end_frame=1.2),
            dict(start_frame=True), dict(kind="telemetry", start_frame=0),
            dict(offset_s=float("nan")), dict(offset_s=float("inf")),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SourceLink("view", "A", **options)
        self.assertTrue(SourceLink("view", "A", start_frame=0, end_frame=0).contains_frame(0))

    def test_reject_missing_or_duplicate_identity(self):
        source = SourceLink("view", "A")
        entry = Participant("p", "Red")
        run = Run("one", "Practice", sources=(source,), participants=(entry,))
        with self.assertRaises(ValueError):
            replace(self.session, event_id=" ")
        with self.assertRaises(ValueError):
            self.session.link_source("absent", source)
        with self.assertRaises(ValueError):
            self.session.add_run(run).add_run(run)
        with self.assertRaises(ValueError):
            run.link_source(source)
        with self.assertRaises(ValueError):
            self.session.add_run(run).add_run(replace(run, id="another"))
        with self.assertRaises(ValueError):
            replace(run, participants=(entry, entry))
        with self.assertRaises(ValueError):
            replace(entry, laps=(Lap(1, 9), Lap(1, 10)))
