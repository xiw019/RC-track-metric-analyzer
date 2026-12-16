"""The analysis read path must work without a video decoder or server."""

import copy
import unittest

from src.analysis.recorded import RecordedAnalysis, recorded_session
from src.domain.race import Lap, Session, Vehicle


class RaceTests(unittest.TestCase):
    def test_passthrough_does_not_project_unrecognized_archive_data(self):
        legacy = {'extension': {'precision': 1.23456789}}
        self.assertIs(RecordedAnalysis(legacy, session_id='saved').payload, legacy)

    def test_timing_without_recording_or_geometry(self):
        lap = Lap(number=1, duration_s=9.000004)
        session = Session('practice', (Vehicle(7, 'Red', (lap,)),))
        self.assertEqual(session.lap_count, 1)
        self.assertIsNone(session.track)
        self.assertIsNone(session.recording_id)
        self.assertIsNone(session.fps)
        self.assertIsNone(lap.trace)
        self.assertEqual(list(session.vehicles[0].telemetry), [])
        self.assertEqual(list(session.vehicles[0].laps_at_frames([0, 1])), [None, None])

    def test_frame_ownership_at_shared_crossings_and_after_skipped_frames(self):
        laps = tuple(Lap(i, 1.0, start_frame=i * 10, end_frame=i * 10 + 10) for i in range(1, 5))
        car = Vehicle(1, 'A', laps)
        self.assertEqual(list(car.laps_at_frames([7, 10, 19, 20, 41, 50])),
                         [None, laps[0], laps[0], laps[1], laps[3], None])

    def test_identity_precision_and_incomplete_profiles(self):
        slow = dict(lap_number=1, lap_time=12.123456789, start_time=1.000001,
                    end_time=13.123457789, start_frame=31, end_frame=394,
                    has_gaps=True, missing_frames=3, estimated=True, start_estimated=True)
        profile = dict(time=[0, .1234], speed=[0, 7.12])
        result = dict(
            video=dict(id='source', fps=30),
            cars=[dict(id=9, name='Same', samples=[], laps=[slow]),
                  dict(id=2, name='Same', samples=[], laps=[dict(lap_number=1, lap_time=10)])],
            chrono=dict(length=23.987654321, path=[[1.5, 2.5]], distance=[0, 1.1234],
                        cars={'2': {'laps': {'1': profile}}, '9': {'laps': {}}}),
            calibration=dict(finish=[[1, 2], [3, 4]], finish_reference=8),
            bird=dict(finish=[[10, 20], [30, 40]]),
        )
        original = copy.deepcopy(result)
        session = recorded_session(result, session_id='saved')
        self.assertEqual((session.id, session.recording_id, session.lap_count), ('saved', 'source', 2))
        self.assertEqual([v.id for v in session.vehicles], [9, 2])
        first, second = (v.laps[0] for v in session.vehicles)
        self.assertEqual((first.start_s, first.end_s, first.duration_s),
                         (1.000001, 13.123457789, 12.123456789))
        self.assertTrue(first.has_gaps and first.estimated and first.start_estimated)
        self.assertIsNone(first.end_estimated)
        self.assertEqual(first.missing_frames, 3)
        self.assertIsNone(first.trace)
        self.assertIs(second.trace.elapsed_s, profile['time'])
        self.assertIs(second.trace.speed_kmh, profile['speed'])
        self.assertIsNone(second.trace.sectors_s)
        self.assertIs(session.track.reference_path_m, result['chrono']['path'])
        self.assertIs(session.track.distance_m, result['chrono']['distance'])
        self.assertIsNone(session.track.sector_boundaries_m)
        self.assertEqual(session.track.reference_length_m, 23.987654321)
        self.assertEqual(session.track.finish_px, ((1, 2), (3, 4)))
        self.assertEqual(session.track.finish_reference_frame, 8)
        self.assertEqual(result, original)

    def test_uncalibrated_session_and_lazy_sample_evidence(self):
        class Rows(list):
            reads = 0

            def __iter__(self):
                self.reads += 1
                return super().__iter__()

        rows = Rows([
            dict(frame=21, state='tracked', observed=True, speed=0),
            dict(frame=22, state='predicted', observed=False, world=[1, 2]),
            dict(frame=23, state='lost', observed=False, recovery=dict(x=123, y=321)),
            dict(frame=24, state='candidate', observed=False),
            dict(frame=25, state='rf-confirmed', observed=True, recovery=dict(score=.9)),
            dict(frame=26, state='bidirectional', observed=True),
            dict(frame=27, state='corrected', observed=True),
        ])
        session = recorded_session(dict(video=dict(id='movie', fps=20),
                                        timing=dict(finish=[[1, 3], [2, 4]]),
                                        cars=[dict(id=7, laps=[], samples=rows)]))
        self.assertEqual(session.id, 'movie')
        self.assertEqual(session.lap_count, 0)
        self.assertIsNone(session.track.reference_length_m)
        self.assertEqual(session.track.finish_px, ((1, 3), (2, 4)))
        self.assertEqual(rows.reads, 0)
        samples = session.vehicles[0].telemetry
        values = list(samples)
        self.assertEqual(values, list(samples))
        self.assertEqual(values[0].time_s, 21 / 20)
        self.assertEqual(values[0].speed_kmh, 0)
        self.assertIsNone(values[1].speed_kmh)
        self.assertIsNone(values[1].position_m)
        self.assertEqual([s.evidence for s in values],
                         ['observed', 'predicted', 'missing', 'candidate', 'recovered', 'recovered', 'corrected'])
        self.assertEqual([s.frame for s in values if s.has_candidate], [23, 24])

    def test_channels_keep_units_and_missing_values(self):
        row = dict(frame=30, observed=True, state='tracked', world=[1.1, 2.0],
                   speed=8.25, accel=-1.5, g_lat=0.0, g_long=-.12, turn_rate_dps=3.5)
        result = dict(video=dict(id='movie', fps=30),
                      cars=[dict(id=2, laps=[], samples=[row])])
        sample, = recorded_session(result).vehicles[0].telemetry
        self.assertEqual((sample.position_m, sample.speed_kmh, sample.acceleration_m_s2),
                         ((1.1, 2.0), 8.25, -1.5))
        self.assertEqual((sample.g_lat, sample.g_long, sample.g_total, sample.turn_rate_dps),
                         (0.0, -.12, None, 3.5))
