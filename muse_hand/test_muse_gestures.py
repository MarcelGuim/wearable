import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from hand_control import HandControl, ServoOutput, WRIST_SWEEP
from live_muse import PulseDetector
from muse_gestures import GestureDetector
from muse_bluetooth import has_active_channels
from gesture_calibration import Calibration, CUES, PAUSE, ACTIVE, Pattern


class GestureTests(unittest.TestCase):
    def test_calibration_learns_blink_channel_polarity_and_validates_held_out_trials(self):
        test = Calibration()
        for cue in CUES:
            for i in range(PAUSE+ACTIVE):
                blink = (i == PAUSE+8 and cue in ('single','double')) or (i==PAUSE+17 and cue=='double')
                jaw = cue=='clench' and PAUSE+8 <= i < PAUSE+23
                test.add((-110 if blink else 0,0,-55 if blink else 0,48 if jaw else 1,1,24 if jaw else 1))
        p = test.fit()
        self.assertTrue(test.result['accepted'])
        self.assertEqual(p['sign'],-1)
        detector = Pattern(p)
        self.assertEqual([e for r in test.trials[-1] if (e:=detector.feed(r))],['double'])

    def test_already_connected_headset_must_have_idle_channels(self):
        device = "/adapter/muse"
        props = {"Notifying": False}
        tree = {device+"/channel":{"org.bluez.GattCharacteristic1":props},
                device+"-other/channel":{"org.bluez.GattCharacteristic1":{"Notifying":True}}}
        self.assertFalse(has_active_channels(tree,device))
        for key in ("Notifying","NotifyAcquired","WriteAcquired"):
            props[key] = True
            self.assertTrue(has_active_channels(tree,device))
            props[key] = False

    def setUp(self):
        self.g = GestureDetector()
        self.rest = np.tile([[-2]*4,[2]*4], (8,1))
        self.blink = self.rest + [0,90,85,0]
        self.jaw = self.rest * [14,1,1,14]
        self.feed(self.rest, 76)

    def feed(self, values, blocks):
        for _ in range(blocks):
            self.g.feed(values)

    def test_single_waits_for_second_blink(self):
        self.feed(self.blink, 2)
        self.feed(self.rest, 8)
        self.assertEqual(self.g.count, 0)
        self.feed(self.rest, 4)
        self.assertEqual((self.g.last, self.g.count), ("single",1))

    def test_double_and_clench_each_emit_once(self):
        self.feed(self.blink, 2)
        self.feed(self.rest, 5)
        self.feed(self.blink, 2)
        self.feed(self.rest, 24)
        self.assertEqual((self.g.last,self.g.count), ("double",1))
        self.feed(self.jaw, 15)
        self.assertEqual(self.g.count, 1)
        self.feed(self.rest, 25)
        self.assertEqual((self.g.last,self.g.count), ("clench",2))

    def test_tilt_clipping_short_jaw_and_reset_do_not_trigger(self):
        self.feed(self.rest+90, 2)
        self.feed(self.rest, 14)
        self.feed(self.jaw, 2)
        self.feed(self.rest, 4)
        self.feed(self.blink, 2)
        self.feed(self.rest, 3)
        self.feed(self.rest*0+2047, 1)
        self.feed(self.rest, 20)
        self.assertEqual(self.g.count,0)
        self.feed(self.blink, 2)
        self.feed(self.rest, 4)
        self.g.reset_events()
        self.feed(self.rest, 20)
        self.assertEqual(self.g.count,0)

    def test_armed_actions_and_cancellable_wrist(self):
        sensor = Mock(detector=PulseDetector(), gesture=self.g, device="Muse Bluetooth",
                      interruptions=0, connection_status="connected")
        sensor.fault.return_value = None
        output = Mock()
        factory = Mock(return_value=output)
        self.now = 0.
        ctl = HandControl(muse_factory=Mock(return_value=sensor), output_factory=factory, clock=lambda:self.now)
        revision = ctl.command("gestures_preview","tab",revision=0)["revision"]
        ctl.muse_factory.assert_called_once_with(bluetooth=True,gestures=True)
        def detect(name):
            sensor.read.side_effect = lambda: self.g._emit(name)
            ctl.process(None)
            sensor.read.side_effect = None
        detect('double')
        factory.assert_not_called()
        self.feed(self.rest,20)
        for user, clear in [('other',True),('tab',False)]:
            with self.assertRaises(ValueError):
                ctl.command("gestures_arm",user,revision=revision,confirmed=clear)
        with patch('hand_control.load_limits',return_value=[(.2,.8)]*5):
            ctl.command("gestures_arm","tab",revision=revision,confirmed=True)
        ctl.process(None)
        factory.assert_not_called()
        detect('single')
        self.assertEqual(output.move.call_args.args[0],[.8,.2,.2,.8,.8])
        detect('clench')
        self.assertEqual(output.move.call_args.args[0],[.8]*5)
        output.move_wrist.assert_not_called()
        detect('double')
        for dt in [1.21,.81]:
            self.now += dt
            ctl.process(None)
        self.assertEqual(output.move_wrist.call_args_list,[call(*step) for step in WRIST_SWEEP])
        detect('double')
        sensor.interruptions = 1
        sensor.connection_status = 'poor_contact'
        ctl.process(None)
        self.assertIsNone(ctl.wrist_step)
        self.assertTrue(ctl.muse_physical)
        self.assertTrue(ctl.gesture_hold)
        self.now += 2
        sensor.connection_status = 'connected'
        self.feed(self.rest,20)
        ctl.process(None)
        self.assertFalse(ctl.gesture_hold)
        ctl.process(None)
        self.assertEqual(output.move_wrist.call_count,4)
        ctl.command('stop','observer',stop_reason='hidden')
        self.assertTrue(ctl.muse_physical)
        detect('double')
        ctl.stop()
        self.now += 2
        ctl.process(None)
        self.assertEqual(output.move_wrist.call_count,5)

    def test_wrist_targets_only_channel_six(self):
        out = ServoOutput.__new__(ServoOutput)
        out.board, out.wrist_center = Mock(),1495
        for offset, duration in WRIST_SWEEP:
            out.move_wrist(offset,duration)
            out.board.pwm_servo_set_position.assert_called_with(duration,[[6,1495+offset]])
