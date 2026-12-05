import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hand_control import HandControl
from live_muse import PulseDetector
from muse_recording import latest_report, waveform_detail, waveform_envelope


class TimedMuseTests(unittest.TestCase):
    def test_zoomed_wave_keeps_original_samples_and_breaks_at_gaps(self):
        path = self.root / "samples.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("block_received_s", "sample_in_block", "TP9", "AF7", "AF8", "TP10", "quality", "segment"))
            for block in range(1100):
                stamp = block/16
                if 61.25 <= stamp < 61.75:
                    continue
                for i in range(16):
                    writer.writerow((stamp, i, block*16+i, 1, 2, 3, "connected", int(stamp >= 61.75)))
        view = waveform_detail(path, 61)["points"]
        self.assertEqual(view[0], [0, 61*256, 1, 2, 3])
        self.assertEqual(view[64], None)
        self.assertEqual(view[65], [.75, int(61.75*256), 1, 2, 3])
        self.assertEqual(view[-1][1], 63*256-1)
        self.assertEqual(waveform_detail(path, 70)["points"], [])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.now = 0.
        self.sensor = Mock(device="Muse headset (Pi Bluetooth)", connection_status="connected",
                           connection_detail="Ready", last_issue="", samples=0, gaps=0,
                           retries=0, interruptions=0, on_block=None)
        self.sensor.detector = PulseDetector()
        self.sensor.detector.quiet, self.sensor.detector.threshold = 8, 12
        self.sensor.bands.drive = [.35]*5
        self.sensor.bands.channels = (0,1,2,3)
        self.sensor.bands.change_db = [0., 1., 2., 3., 4.]
        self.board = Mock()
        self.board.board.get_battery.return_value = 7960
        self.ctl = HandControl(output_factory=lambda: self.board, clock=lambda: self.now,
                               muse_factory=lambda **_: self.sensor, recording_root=self.root)

    def start(self, minutes=10):
        self.ctl.command("timed_start", "tab", revision=0, duration=minutes*60)
        self.ctl.watchdog()

    def arm(self):
        with patch("hand_control.load_limits", return_value=[(.1,.8)]*5):
            self.ctl.command("bands_arm", "tab", revision=self.ctl.generation, confirmed=True)

    def test_deadline_is_wall_clock_even_through_reconnect_and_hidden_tab(self):
        self.board.board.get_battery.return_value = None
        self.start()
        self.assertIsNone(self.ctl.timed.start)
        self.now = 12
        self.board.board.get_battery.return_value = 8000
        self.ctl.watchdog()
        self.assertEqual(self.ctl.timed.start, 12)
        block = np.arange(64).reshape(16, 4)
        self.sensor.on_block(block, self.sensor)
        self.sensor.connection_status = "poor_contact"
        self.sensor.interruptions += 1
        self.sensor.on_block(block, self.sensor)
        self.ctl.command("stop", "tab", stop_reason="hidden")
        self.sensor.retries += 2
        self.sensor.connection_status = "reconnecting"
        self.now = 611.9
        self.ctl.watchdog()
        self.assertIsNotNone(self.ctl.timed)
        self.now = 612
        self.ctl.watchdog()
        self.assertIsNone(self.ctl.timed)
        report = latest_report(self.root)
        self.assertEqual((report["phase"], report["elapsed"], report["samples"]), ("completed", 600, 32))
        self.assertEqual((report["usable_samples"], report["poor_contact_samples"], report["bluetooth_retries"]), (16,16,2))
        self.assertEqual(report["mean_band_db"]["gamma"], 4)
        with (self.root / report["id"] / "samples.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual((len(rows), rows[-1]["TP10"], rows[-1]["quality"]), (32, "63", "poor_contact"))
        path = self.root / report["id"] / "samples.csv"
        chart = waveform_envelope(path, 600, path.stat().st_mtime_ns)
        self.assertEqual(chart["ranges"][0][3], [3,63])
        self.assertTrue(all(v is None for v in chart["ranges"][1:]))
        self.board.move.assert_not_called()
        self.sensor.close.assert_called_once()

    def test_short_and_long_signal_holds_resume_with_valid_owner(self):
        self.start(1)
        self.arm()
        self.ctl.process(None)
        self.assertEqual(self.board.move.call_count, 1)
        self.sensor.interruptions += 1
        self.sensor.connection_status = "calibrating"
        self.now = 1
        self.ctl.process(None)
        self.assertEqual(self.board.move.call_count, 1)
        self.assertTrue(self.ctl.muse_physical)
        self.sensor.connection_status = "connected"
        self.now = 7
        self.ctl.command("heartbeat","tab")
        self.ctl.process(None)
        self.assertEqual(self.board.move.call_count, 2)
        self.sensor.connection_status = "reconnecting"
        self.now = 8
        self.ctl.watchdog()
        for self.now in (12, 17, 23, 24):
            self.ctl.command("heartbeat","tab")
        self.assertTrue(self.ctl.muse_physical)
        self.assertEqual(self.board.move.call_count, 2)
        self.sensor.connection_status = "partial"
        self.ctl.process(None)
        self.assertEqual(self.board.move.call_count, 3)
        self.ctl.command("timed_detach","tab")
        self.assertFalse(self.ctl.muse_physical)
        self.assertIsNotNone(self.ctl.timed)
        self.ctl.command("stop","tab")
        self.assertEqual(self.ctl.last_report["phase"],"ended_early")

    def test_validation_and_failed_preflight_never_start_recording_or_motors(self):
        for seconds in (True, 59, 61, 7260, "600"):
            with self.assertRaises(ValueError):
                self.ctl.command("timed_start","tab",revision=0,duration=seconds)
        self.board.board.get_battery.return_value = None
        self.start()
        self.now = 90
        self.ctl.watchdog()
        self.assertEqual(self.ctl.last_report["phase"],"did_not_start")
        self.assertFalse(list(self.root.iterdir()))
        self.board.move.assert_not_called()
