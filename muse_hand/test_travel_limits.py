import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from hand_control import HandControl
from travel_limits import load_limits, clamp_targets, map_targets, FINGERS


class LimitTests(unittest.TestCase):
    def test_normalized_playback_uses_requested_20_to_80_range(self):
        from session_playback import DATASET
        bounds=[(.2,.8)]*5
        self.assertEqual(map_targets([0]*5,bounds),[.2]*5)
        for value in map_targets([1]*5,bounds): self.assertAlmostEqual(value,.8)
        targets=[map_targets(row['normalized'],bounds) for row in DATASET['rows'] if row['quality_ok']]
        for i in range(5):
            self.assertAlmostEqual(min(t[i] for t in targets),.2)
            self.assertAlmostEqual(max(t[i] for t in targets),.8)
        self.assertTrue(all(.2<=v<=.8000000001 for t in targets for v in t))

    def test_unverified_physical_start_does_not_open_hardware(self):
        output=Mock()
        control=HandControl(output_factory=output)
        with patch('hand_control.load_limits', side_effect=ValueError('Unverified')):
            with self.assertRaises(ValueError):
                control.command('session_run','test',confirmed=True,revision=0)
        self.assertEqual(control.mode,'preview')
        output.assert_not_called()

    def test_validation_and_inward_margin(self):
        data={'verified':True,'verification_note':'Mock limits for software test only',
              'fingers':{n:{'min_curl':.1,'max_curl':.8,'margin':.05} for n in FINGERS}}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'limits.json'
            path.write_text(json.dumps(data))
            bounds=load_limits(path)
            self.assertAlmostEqual(bounds[0][0],.15)
            self.assertAlmostEqual(bounds[0][1],.75)
            self.assertEqual(clamp_targets([-4,5,.4,.2,.6],bounds)[1],.75)
            for key,value in [('min_curl',False),('max_curl',1.2),('margin',-.01),('max_curl',float('nan')),('min_curl',.79)]:
                bad=json.loads(json.dumps(data)); bad['fingers']['Thumb'][key]=value
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError): load_limits(path)
            for verified in (False,'true',1):
                bad={**data,'verified':verified};path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):load_limits(path)

    def test_physical_path_clamps_before_motor_output(self):
        now=[0.0]; output=Mock(); output.move.return_value=[]
        control=HandControl(output_factory=lambda:output,clock=lambda:now[0])
        bounds=[(.20,.21),(.30,.31),(.40,.41),(.50,.51),(.60,.61)]
        with patch('hand_control.load_limits',return_value=bounds):
            control.command('session_run','test',confirmed=True,revision=0)
        for tick in range(281):
            now[0]=tick*.05
            control.command('heartbeat','test');control.process(None)
        self.assertTrue(output.move.called)
        for call in output.move.call_args_list:
            for target,(low,high) in zip(call.args[0],bounds):
                self.assertTrue(low<=target<=high)
        control.close();output.park.assert_not_called()


if __name__=='__main__':unittest.main()
