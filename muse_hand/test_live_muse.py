import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from hand_control import HandControl
from live_muse import BLOCK, BandPower, MuseInput, PulseDetector, receiver_device
from muse_bluetooth import GAP_ROW, PacketGroup


class MuseTests(unittest.TestCase):
    def make_input(self):
        child = Mock()
        child.poll.return_value = None
        self.spawn = self.enter_patch("live_muse.subprocess.Popen", return_value=child)
        self.enter_patch("live_muse.os.set_blocking")
        self.read_pipe = self.enter_patch("live_muse.os.read")
        self.now = self.enter_patch("live_muse.time.monotonic", return_value=10.)
        sensor = MuseInput(bluetooth=True, continuous=True)
        self.addCleanup(sensor.close)
        return sensor

    def enter_patch(self, name, **kwargs):
        context = patch(name, **kwargs)
        self.addCleanup(context.stop)
        return context.start()

    def test_one_clipped_contact_keeps_three_channels_and_all_finger_targets(self):
        sensor = self.make_input()
        board = Mock()
        ctl = HandControl(output_factory=lambda: board, muse_factory=lambda **_: sensor)
        ctl.command("bands_preview", "tab", revision=0)
        clean = np.tile([[-20]*4, [20]*4], (8, 1)).astype("<i2")
        self.read_pipe.return_value = clean.tobytes()
        for _ in range(110):
            ctl.process(None)
        with patch("hand_control.load_limits", return_value=[(.2, .8)]*5):
            ctl.command("bands_arm", "tab", confirmed=True, revision=ctl.generation)
        ctl.process(None)
        self.assertEqual(board.move.call_count, 1)
        poor = clean.copy()
        poor[:, 1] = 2047
        self.read_pipe.return_value = poor.tobytes()
        ctl.process(None)
        self.assertEqual(sensor.connection_status, "partial")
        self.assertIn("AF7", sensor.connection_detail)
        self.assertEqual(ctl.mode, "bands")
        self.assertTrue(ctl.muse_physical)
        self.assertEqual(sensor.bands.channels,(0,2,3))
        self.assertEqual(len(sensor.bands.drive),5)
        self.assertEqual(board.move.call_count,2)
        self.read_pipe.return_value = clean.tobytes()
        for _ in range(110):
            ctl.process(None)
        self.assertEqual(sensor.connection_status, "connected")
        self.assertEqual(self.spawn.call_count, 1)
        self.assertGreater(board.move.call_count, 2)

    def test_bad_channels_cannot_bias_band_estimates_and_reference_survives_hold(self):
        sensor = self.make_input()
        phase = np.arange(16)*2*np.pi/16
        block = (np.sin(phase)[:,None]*np.array([20,60,100,180])).astype("<i2")
        for _ in range(110):
            sensor._measure(block)
        reference = sensor.bands.reference
        partial = block.copy()
        partial[:, :2] = 2047
        for _ in range(40):
            sensor._measure(partial)
        self.assertEqual(sensor.connection_status,"partial")
        self.assertTrue(np.allclose(sensor.bands.change_db,0,atol=.02))
        sensor._measure(np.full_like(block,2047))
        self.assertIsNone(sensor.bands.drive)
        self.assertEqual(sensor.connection_status,"poor_contact")
        for _ in range(32):
            sensor._measure(block)
        self.assertIs(sensor.bands.reference,reference)
        self.assertEqual(sensor.connection_status,"connected")

    def test_split_gap_marker_flushes_partial_block_and_fft(self):
        sensor = self.make_input()
        row = np.array([1, 2, 3, 4], dtype="<i2").tobytes()
        self.read_pipe.side_effect = [row * 23 + GAP_ROW[:3], GAP_ROW[3:] + row * 11]
        sensor.read()
        sensor.read()
        self.assertEqual((sensor.samples, sensor.gaps), (34, 1))
        self.assertEqual(len(sensor.bands.blocks), 0)
        self.assertEqual(sensor.signal_input, row * 11)
        self.assertEqual(self.spawn.call_count, 1)

    def test_link_loss_retries_then_accepts_new_data(self):
        sensor = self.make_input()
        first = sensor.process
        first.poll.return_value = 1
        first.stderr.read.return_value = b"Bluetooth link closed"
        self.assertIsNone(sensor.fault())
        self.assertEqual(sensor.connection_status, "reconnecting")
        self.assertEqual(sensor.interruptions, 1)
        self.assertIn("Bluetooth link closed", sensor.last_issue)
        self.now.return_value = 11.9
        sensor.read()
        self.assertEqual(self.spawn.call_count, 1)
        second = Mock()
        second.poll.return_value = None
        self.spawn.return_value = second
        self.now.return_value = 12.
        self.read_pipe.return_value = np.arange(64, dtype="<i2").tobytes()
        sensor.read()
        self.assertEqual(sensor.retries, 1)
        self.assertEqual(sensor.samples, 16)
        self.assertEqual(sensor.connection_status, "calibrating")

    def test_slow_fast_ratio_uses_linear_power_and_clears_on_contact_loss(self):
        bands = BandPower()
        t = np.arange(256)/256
        # Power is proportional to squared amplitude. (30²+40²)/(20²+10²) = 5.
        mix = sum(a*np.sin(2*np.pi*f*t) for a,f in ((30,6),(40,10),(20,20),(10,38)))
        for _ in range(7):
            for block in np.split(np.repeat(mix[:, None], 4, axis=1), 16):
                bands.feed(block)
        self.assertAlmostEqual(bands.slow_fast_ratio, 5., places=2)
        self.assertAlmostEqual(bands.engagement, .16, places=2)
        bands.feed(np.zeros((16,4)))
        self.assertIsNone(bands.slow_fast_ratio)
        self.assertIsNone(bands.engagement)

    def test_fast_wave_response_changes_targets_and_preserves_band_measurements(self):
        normal, fast = BandPower(), BandPower()
        t = np.arange(256)/256
        for sec in range(7):
            signal = (15 if sec<6 else 150)*np.sin(2*np.pi*10*t)
            for block in np.split(np.repeat(signal[:,None],4,axis=1),16):
                previous_normal, previous_fast = normal.previous[2], fast.previous[2]
                normal.feed(block)
                fast.feed(block, 2.)
                if fast.previous[2]-previous_fast > .1599:
                    self.assertAlmostEqual(normal.previous[2]-previous_normal,.08)
                    self.assertAlmostEqual(fast.previous[2]-previous_fast,.16)
                    self.assertEqual(normal.change_db,fast.change_db)
                    return
        self.fail("Expected the alpha target to rise")

    def test_each_frequency_drives_only_its_assigned_finger(self):
        freq = np.array([2., 6., 10., 20., 38.])
        time = np.arange(256) / 256
        tones = np.sin(2*np.pi*time[:, None]*freq)
        for selected in range(5):
            with self.subTest(selected=selected):
                bands = BandPower()
                for second in range(10):
                    levels = np.full(5, 15.)
                    if second >= 6:
                        levels[selected] = 55.
                    samples = np.tile((tones @ levels)[:, None], (1, 4))
                    for block in np.split(samples, 16):
                        bands.feed(block)
                    if second < 5:
                        self.assertIsNone(bands.drive)
                self.assertGreater(bands.drive[selected], .8)
                np.testing.assert_allclose(np.delete(bands.drive, selected), .35, atol=.01)
                self.assertGreater(bands.change_db[selected], 10)

    def test_continuous_preview_arm_targets_and_loss(self):
        sensor = Mock(device="Pi Bluetooth")
        sensor.detector = PulseDetector()
        sensor.detector.threshold, sensor.detector.quiet = 30, 8
        sensor.bands = BandPower()
        sensor.fault.return_value = None
        board = Mock()
        factory = Mock(return_value=board)
        ctl = HandControl(output_factory=factory, muse_factory=Mock(return_value=sensor))
        revision = ctl.command("bands_preview", "tab", revision=0)["revision"]
        revision = ctl.command("speed", "tab", speed=2, revision=revision)["revision"]
        self.assertEqual(sensor.wave_speed, 2.)
        with self.assertRaises(ValueError):
            ctl.command("speed", "other", speed=.5, revision=revision)
        ctl.muse_factory.assert_called_once_with(bluetooth=True, continuous=True)
        with self.assertRaisesRegex(ValueError, "six-second"):
            ctl.command("bands_arm", "tab", confirmed=True, revision=revision)
        sensor.bands.drive = [0., .25, .5, .75, 1.]
        sensor.bands.change_db = [-10, -2, 3, 9, 15]
        ctl.process(None)
        factory.assert_not_called()
        for action, owner, clear in [("muse_arm","tab",True), ("bands_arm","other",True), ("bands_arm","tab",False)]:
            with self.assertRaises(ValueError):
                ctl.command(action, owner, confirmed=clear, revision=revision)
        with patch("hand_control.load_limits", return_value=[(.2,.8)]*4+[None]):
            ctl.command("bands_arm", "tab", confirmed=True, revision=revision)
        ctl.process(None)
        target = board.move.call_args.args[0]
        self.assertEqual(board.speed, 2.)
        with self.assertRaises(ValueError):
            ctl.command("speed", "tab", speed=.5, revision=ctl.generation)
        np.testing.assert_allclose(target[:4], [.2, .35, .5, .65])
        self.assertIsNone(target[4])
        sensor.bands.drive = [1., 0., .25, .5, .7]
        ctl.process(None)
        np.testing.assert_allclose(board.move.call_args.args[0][:4], [.8,.2,.35,.5])
        sensor.fault.return_value = "Bluetooth disconnected"
        ctl.process(None)
        self.assertEqual(ctl.mode, "preview")
        self.assertEqual(board.move.call_count, 2)
        ctl.close()
        board.park.assert_not_called()

    def test_bluetooth_aligns_channels_and_resyncs_after_missing_frames(self):
        import struct

        packets = PacketGroup()
        def frame(seq):
            output = None
            for ch in (2, 0, 3, 1):
                code = 2048 + ch
                pair = ((code << 12) | code).to_bytes(3, "big")
                output = packets.add(ch, seq.to_bytes(2, "big") + pair * 6)
            return None if output is None else list(struct.iter_unpack("<4h", output))
        self.assertEqual(frame(65535), [(0, 1, 2, 3)] * 12)
        self.assertEqual(frame(0), [(0, 1, 2, 3)] * 12)
        self.assertEqual(frame(2), [(0, 1, 2, 3)] * 12)
        self.assertTrue(packets.gap)
        self.assertIsNone(frame(1))
        self.assertEqual(frame(3), [(0, 1, 2, 3)] * 12)
        self.assertFalse(packets.gap)

    def test_selects_only_four_channel_muse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            card = root / "card2"
            card.mkdir()
            stream = card / "stream0"
            stream.write_text("USB Camera\nCapture:\n  Channels: 4")
            with self.assertRaises(ValueError):
                receiver_device(root)
            stream.write_text("MuseYcal EEG\nCapture:\n  Channels: 4")
            self.assertEqual(receiver_device(root), "plughw:2,0")

    def test_baseline_and_distinct_pulses(self):
        detector = PulseDetector()
        quiet = np.tile(np.array([[-10., 10., -9., 9.], [10., -10., 9., -9.]]), (BLOCK//2, 1))
        for _ in range(70):
            detector.feed(quiet)
        self.assertIsNotNone(detector.threshold)
        self.assertEqual(detector.events, 0)
        detector.feed(quiet * 10)
        detector.feed(quiet)
        self.assertEqual(detector.events, 1)
        for _ in range(15):
            detector.feed(quiet * 10)
        detector.feed(quiet)
        self.assertEqual(detector.events, 1)
        with self.assertRaisesRegex(ValueError, "flat"):
            for _ in range(6):
                detector.feed(np.zeros_like(quiet))

    def test_preview_arm_event_and_disconnect(self):
        source = Mock(device="plughw:2,0")
        source.detector = PulseDetector()
        source.detector.threshold, source.detector.quiet = 100., 8
        source.fault.return_value = None
        output = Mock()
        factory = Mock(return_value=output)
        control = HandControl(output_factory=factory, muse_factory=lambda: source)
        state = control.command("muse_preview", "owner", revision=0)
        control.process(None)
        for owner, clear, revision in [("other", True, 1), ("owner", False, 1), ("owner", True, 0)]:
            with self.assertRaises(ValueError):
                control.command("muse_arm", owner, confirmed=clear, revision=revision, finger=1)
        with patch("hand_control.load_limits", return_value=[(.2, .8)]*5):
            control.command("muse_arm", "owner", confirmed=True, finger=1, revision=state["revision"])
        control.process(None)
        factory.assert_not_called()
        source.read.side_effect = lambda: setattr(source.detector, "events", source.detector.events + 1)
        control.process(None)
        self.assertEqual(output.move.call_args.args[0], [None, .5, None, None, None])
        control.process(None)
        self.assertAlmostEqual(output.move.call_args.args[0][1], .35)
        source.fault.return_value = "USB disconnected"
        control.watchdog()
        source.close.assert_called_once()
        self.assertEqual(control.mode, "preview")
        self.assertEqual(output.move.call_count, 2)
        control.close()
        output.park.assert_not_called()


if __name__ == "__main__":
    unittest.main()
