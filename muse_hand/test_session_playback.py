"""Recorded playback checks, with fake motors only."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import session_playback as session
from hand_control import HandControl


class RecordedDataTests(unittest.TestCase):
    def test_real_session_time_quality_and_fixed_mapping(self):
        rows = session.DATASET["rows"]
        self.assertEqual(len(rows), 593)
        self.assertAlmostEqual(session.DURATION, 59.311)
        held = [0.15] * 5
        for row in rows:
            if row["quality_ok"]:
                expected = [0.15 + 0.30 * value for value in row["average_5s"]]
                for actual, value in zip(row["finger_curls"], expected):
                    self.assertAlmostEqual(actual, value)
                held = row["finger_curls"]
            else:
                self.assertEqual(row["finger_curls"], held)
            self.assertTrue(all(0.15 <= value <= 0.45 for value in row["finger_curls"]))
            if row["time_s"] < 5:
                self.assertFalse(row["quality_ok"])
        self.assertGreater(sum(row["quality_ok"] for row in rows), 0)

    def test_causal_lookup_and_invalid_time(self):
        self.assertEqual(session.sample_at(-1), session.DATASET["rows"][0])
        self.assertEqual(session.sample_at(0.082), session.DATASET["rows"][0])
        self.assertEqual(session.sample_at(999), session.DATASET["rows"][-1])
        with self.assertRaises(ValueError):
            session.sample_at(float("nan"))

    def test_bad_csv_fails_closed(self):
        with session.SESSION_CSV.open() as stream:
            original = list(csv.DictReader(stream))[:3]
        for field, value in (("time_s", "nan"), ("time_s", "2.13"),
                             ("avg_alpha_rel_5s", "inf"), ("avg_beta_rel", "-0.1"),
                             ("avg_theta_rel_5s", "1.1")):
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as folder:
                rows = [dict(row) for row in original]
                rows[1][field] = value
                path = Path(folder) / "invalid.csv"
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    session.load_dataset(path)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.csv"
            path.write_text("time_s,x\n0,1\n")
            with self.assertRaises(ValueError):
                session.load_dataset(path)

    def test_actual_scheduler_with_read_only_device_endpoints(self):
        result = session.simulate([2100, 900, 900, 900, 900], [1000, 2050, 2050, 2050, 2050])
        self.assertTrue(result["bounds_ok"])
        self.assertTrue(result["wrist_untouched"])
        self.assertLessEqual(result["max_step_after_first"], 60)
        self.assertGreater(len(result["writes"]), 0)
        self.assertGreaterEqual(result["writes"][0]["time_s"], 5)
        self.assertEqual(result["writes"][0]["duration"], 1.2)
        for write in result["writes"]:
            self.assertTrue(session.sample_at(write["time_s"])["quality_ok"])
            self.assertGreaterEqual(write["duration"], .15)


class SessionControlTests(unittest.TestCase):
    def setUp(self):
        limits = patch('hand_control.load_limits', return_value=[(.1, .8)] * 5)
        limits.start()
        self.addCleanup(limits.stop)
        self.now = 0.0
        self.output = Mock()
        self.output.move.return_value = [1500] * 5
        self.factory = Mock(return_value=self.output)
        self.tracker = Mock(side_effect=AssertionError("No tracker needed"))
        self.control = HandControl(output_factory=self.factory, tracker_factory=self.tracker,
                                   clock=lambda: self.now)

    def advance(self, end):
        while self.now < end:
            self.now = min(end, self.now + .05)
            self.control.command("heartbeat", "tab")
            self.control.process(None)

    def test_preview_never_opens_or_parks_hardware(self):
        self.control.command("session_preview", "tab", revision=self.control.generation)
        self.advance(session.DURATION + .1)
        self.assertEqual(self.control.mode, "preview")
        self.assertEqual(self.control.session_elapsed, session.DURATION)
        self.control.close()
        self.factory.assert_not_called()
        self.tracker.assert_not_called()

    def test_physical_requires_confirmation_and_clean_history(self):
        with self.assertRaises(ValueError):
            self.control.command("session_run", "tab", revision=self.control.generation)
        self.control.speed = 2
        self.control.command("session_run", "tab", confirmed=True, revision=self.control.generation)
        self.advance(4.9)
        self.factory.assert_not_called()
        first_clean = next(row["time_s"] for row in session.DATASET["rows"] if row["quality_ok"])
        self.advance(first_clean + .1)
        self.factory.assert_called_once()
        self.assertEqual(self.output.speed, 1)
        self.assertGreater(self.output.move.call_count, 0)
        self.advance(session.DURATION + .1)
        calls = self.output.move.call_count
        self.control.process(None)
        self.assertEqual(self.output.move.call_count, calls)
        self.control.close()
        self.output.park.assert_not_called()

    def test_stop_and_mode_conflicts(self):
        self.control.command("session_run", "tab", confirmed=True, revision=self.control.generation)
        for action in ("track", "manual", "demo_run", "session_run"):
            with self.assertRaises(ValueError):
                self.control.command(action, "tab", confirmed=True, revision=self.control.generation)
        with self.assertRaises(ValueError):
            self.control.command("session_run", "other", confirmed=True, revision=self.control.generation)
        first_clean = next(row["time_s"] for row in session.DATASET["rows"] if row["quality_ok"])
        self.advance(first_clean + .1)
        self.control.command("stop", "tab")
        calls = self.output.move.call_count
        self.control.process(None)
        self.assertEqual(self.output.move.call_count, calls)

    def test_camera_and_browser_watchdogs(self):
        for delay, reason in ((.9, "Camera stalled"), (8.1, "no heartbeat")):
            with self.subTest(delay=delay):
                self.control.command("session_run", "tab", confirmed=True, revision=self.control.generation)
                self.now += delay
                self.control.watchdog()
                self.assertEqual(self.control.mode, "preview")
                self.assertIn(reason, self.control.message)
        self.factory.assert_not_called()

    def test_preview_after_prior_movement_does_not_park(self):
        self.control.output = self.output
        self.control.command("session_preview", "tab", revision=self.control.generation)
        self.advance(.5)
        self.control.close()
        self.output.move.assert_not_called()
        self.output.park.assert_not_called()
        self.output.close.assert_called_once()

    def test_stale_start_cannot_rearm_after_stop(self):
        revision = self.control.generation
        self.control.command("stop", "tab")
        for action in ("session_preview", "session_run"):
            for stale in (revision, None, True):
                with self.subTest(action=action, revision=stale), self.assertRaisesRegex(ValueError, "Session changed"):
                    self.control.command(action, "tab", confirmed=True, revision=stale)
        self.assertEqual(self.control.mode, "preview")
        self.control.close()
        self.factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
