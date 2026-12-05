import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from live_muse import ELECTRODES
from performance_report import performance_report


class PerformanceTests(unittest.TestCase):
    def write(self, root, values, elapsed=600):
        (root/"report.json").write_text(json.dumps({"elapsed":elapsed}))
        with (root/"samples.csv").open("w", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(("block_received_s","sample_in_block",*ELECTRODES,"quality","segment","electrodes_used"))
            for tick, block in enumerate(values):
                rows.writerows((tick/16,i,*v,"connected",0," ".join(ELECTRODES)) for i,v in enumerate(block))

    def test_detected_events_and_missing_minutes(self):
        rest = np.tile([[-2]*4,[2]*4], (8,1))
        blink, jaw = rest+[0,90,85,0], rest*[14,1,1,14]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root,[rest]*76+[blink]*2+[rest]*5+[blink]*2+[rest]*24+[jaw]*15+[rest]*25)
            data = performance_report(root)
            self.assertEqual(len(data["passages"]),20)
            first,last = data["passages"][0],data["passages"][-1]
            self.assertEqual((first["blink"],first["jaw"]),(2,1))
            self.assertGreater(first["gesture_s"],0)
            self.assertIsNone(first["bpm"])
            self.assertEqual((last["eeg_s"],last["gesture_s"],last["start"],last["end"]),(0,0,570,600))

    def test_beta_ratio_clean_windows_and_motion_screen(self):
        t=np.arange(256)/256
        trace=np.rint(20*np.sin(2*np.pi*6*t)+20*np.sin(2*np.pi*10*t)+40*np.sin(2*np.pi*20*t))
        blocks=np.split(np.repeat(trace[:,None].astype(int),4,axis=1),16)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.write(root,blocks*8,8)
            (root/"sensor-timeline.json").write_text(json.dumps([[t,{"gyro":40 if t==3 else 2,"bpm":75}] for t in range(8)]))
            report=performance_report(root)
            part=report["passages"][0]
            self.assertEqual(report["band_seconds"],6)
            self.assertEqual(report["engagement_seconds"],6)
            self.assertAlmostEqual(report["engagement"],2,delta=.04)
            self.assertEqual(report["channel_seconds"],dict.fromkeys(ELECTRODES,8))
            self.assertEqual(len([p for p in report["band_timeline"] if p]),3)
            self.assertIsNone(report["band_timeline"][1])
            self.assertAlmostEqual(sum(report["band_average"]),100,delta=.05)
            np.testing.assert_allclose(report["band_average"],part["bands"],atol=.05)
            self.assertEqual(part["eeg_s"],6)
            self.assertAlmostEqual(part["engagement"],2,delta=.04)
            self.assertAlmostEqual(sum(part["bands"]),100,delta=.2)
            self.assertEqual((part["bpm"],part["pulse_s"]),(75,8))
