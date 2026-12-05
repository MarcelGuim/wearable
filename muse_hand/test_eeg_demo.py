"""Synthetic dataset and playback tests; no hardware is opened."""

import csv
import io
import unittest
from unittest.mock import Mock

import eeg_demo as demo
from hand_control import HandControl


class DemoTests(unittest.TestCase):
    def test_dataset_window_and_bounds(self):
        rows = demo.DATASET["rows"]
        self.assertEqual(len(rows), 301)
        self.assertEqual(rows[0]["time_s"], -5)
        self.assertEqual(rows[-1]["time_s"], 10)
        for index, row in enumerate(rows):
            if row["warmup"]:
                continue
            window = rows[index - 99:index + 1]
            self.assertEqual(len(window), 100)
            for finger in range(5):
                expected = sum(item["features"][finger] for item in window) / 100
                self.assertAlmostEqual(row["average_5s"][finger], expected, places=5)
                self.assertTrue(0.15 <= row["finger_curls"][finger] <= 0.65)
        for finger in range(5):
            self.assertGreater(max(row["finger_curls"][finger] for row in rows), 0.5)

    def test_csv_and_interpolation(self):
        rows = list(csv.DictReader(io.StringIO(demo.csv_data().decode())))
        self.assertEqual(len(rows), 301)
        self.assertTrue(all(row["synthetic"] == "1" for row in rows))
        expected = [(a + b) / 2 for a, b in zip(demo.targets_at(1), demo.targets_at(1.05))]
        for actual, value in zip(demo.targets_at(1.025), expected):
            self.assertAlmostEqual(actual, value)

    def test_preview_and_ten_second_completion(self):
        now = [0.0]
        factory = Mock(side_effect=AssertionError("No hardware in chart preview"))
        control = HandControl(output_factory=factory, tracker_factory=factory, clock=lambda: now[0])
        control.command("demo_preview", "tab")
        for tick in range(1, 101):
            now[0] = tick / 10
            control.command("heartbeat", "tab")
            control.process(None)
        self.assertEqual(control.mode, "preview")
        self.assertEqual(control.demo_elapsed, 10)
        factory.assert_not_called()

    def test_physical_demo_requires_confirmation_and_stops(self):
        now = [0.0]
        output = Mock()
        output.move.return_value = [1500] * 5
        factory = Mock(return_value=output)
        control = HandControl(output_factory=factory, clock=lambda: now[0])
        with self.assertRaises(ValueError):
            control.command("demo_run", "tab")
        control.command("demo_run", "tab", confirmed=True)
        factory.assert_not_called()
        control.process(None)
        output.move.assert_called_once()
        control.command("stop", "tab")
        control.process(None)
        output.move.assert_called_once()

    def test_demo_disarms_on_stall_and_cannot_change_modes(self):
        now = [0.0]
        control = HandControl(clock=lambda: now[0])
        control.command("demo_preview", "tab")
        for action in ("track", "manual", "demo_run"):
            with self.assertRaises(ValueError):
                control.command(action, "tab", confirmed=True)
        now[0] = 0.9
        control.watchdog()
        self.assertEqual(control.mode, "preview")
        self.assertIn("Camera stalled", control.message)

    def test_physical_demo_finishes_without_parking_or_replaying(self):
        now = [0.0]
        output = Mock()
        output.move.return_value = [1500] * 5
        control = HandControl(output_factory=lambda: output, clock=lambda: now[0])
        control.command("demo_run", "tab", confirmed=True)
        for tick in range(1, 101):
            now[0] = tick / 10
            control.command("heartbeat", "tab")
            control.process(None)
        self.assertEqual(control.mode, "preview")
        count = output.move.call_count
        self.assertGreater(count, 0)
        control.process(None)
        self.assertEqual(output.move.call_count, count)
        output.park.assert_not_called()

    def test_other_tab_and_lost_heartbeat_cannot_drive_demo(self):
        now = [0.0]
        control = HandControl(clock=lambda: now[0])
        control.command("demo_preview", "owner")
        with self.assertRaises(ValueError):
            control.command("demo_run", "other", confirmed=True)
        now[0] = 8.1
        control.watchdog()
        self.assertEqual(control.mode, "preview")
        self.assertIn("no heartbeat", control.message)


if __name__ == "__main__":
    unittest.main()