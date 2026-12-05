import csv
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

from live_muse import MuseInput
from muse_bluetooth import AUX_FRAME
from muse_sensors import MotionSensors, SensorRecording


class SensorTests(unittest.TestCase):
    def test_frames_split_inside_optical_data_do_not_enter_eeg(self):
        process = Mock()
        process.poll.return_value = None
        with patch("live_muse.subprocess.Popen", return_value=process), patch("live_muse.os.set_blocking"):
            sensor = MuseInput(bluetooth=True, continuous=True)
        self.addCleanup(sensor.close)
        packet = bytes.fromhex("ffff") + struct.pack(">9h", *range(9))
        frame = AUX_FRAME.pack(-32767, 9, 20., packet)
        with patch("live_muse.os.read", side_effect=[bytes(8)+frame[:9], frame[9:]+bytes(8)]):
            sensor.read()
            sensor.read()
        self.assertEqual(sensor.samples, 2)
        self.assertEqual(sensor.signal_input, bytes(16))
        self.assertEqual(len(sensor.motion.rows["gyro"]), 3)
        self.assertIsNone(sensor.motion.turn(23.))

    def test_raw_record_and_pulse_quality(self):
        motion = MotionSensors()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rec = SensorRecording(root, 10, 60)
            motion.on_packet = rec.packet
            events = [(i*3/52,9,i) for i in range(225)]
            events += [(i*6/64,n,i) for i in range(140) for n in (16,17)]
            for t,n,i in sorted(events):
                if n == 9:
                    data = bytes(18)
                else:
                    data = b"".join(round(10000+250*math.sin(2*math.pi*1.25*(6*i+j)/64)).to_bytes(3,"big") for j in range(6))
                motion.feed(n,10+t,i.to_bytes(2,"big")+data)
            bpm = motion.pulse(23.)
            self.assertAlmostEqual(bpm,75,delta=2)
            self.assertIsNone(motion.pulse(30.))
            motion.feed(17,23.2,b"\x02\x00"+bytes(18))
            self.assertIsNone(motion.pulse(23.2))
            summary = rec.finish()
            self.assertGreater(summary["pulse_seconds"],0)
            self.assertAlmostEqual(summary["median_bpm"],75,delta=2)
            with (root/"sensors.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),sum(summary["samples"].values()))
            self.assertGreaterEqual(float(rows[0]["session_s"]),0)
            timeline=json.loads((root/"sensor-timeline.json").read_text())
            self.assertIn("ppg2",timeline[-1][1])
