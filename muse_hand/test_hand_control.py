"""Hardware-free tests: python3 -B -m unittest discover -s project -v.

No camera, vendor SDK, UART, or real ServoOutput constructor is used.
"""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

try:  # Support both discovery and package-qualified unittest invocation.
    from . import hand_control as hc
except ImportError:
    import hand_control as hc

try:
    import yaml
except ImportError:
    yaml = None


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeTracker:
    def __init__(self):
        self.curls = [0.0] * 5
        self.count = 1
        self.image = object()
        self.calls = []
        self.during_process = None
        self.error = None
        self.closed = False

    def process(self, frame, orientation):
        self.calls.append((frame, orientation))
        if self.during_process:
            self.during_process()
        if self.error:
            raise self.error
        curls = None if self.curls is None else list(self.curls)
        return self.image, curls, self.count

    def close(self):
        self.closed = True


class FakeOutput:
    def __init__(self):
        self.moves = []
        self.begins = 0
        self.closed = False
        self.error = None
        self.pulses = [1500] * 5

    def begin(self):
        self.begins += 1

    def move(self, curls, now):
        if self.error:
            raise self.error
        self.moves.append((list(curls), now))
        return list(self.pulses)

    def park(self, curls):
        self.parks = getattr(self, "parks", []) + [list(curls)]
        if getattr(self, "park_error", None):
            raise self.park_error
        return list(self.pulses)

    def close(self):
        self.closed = True


class HardwareFreeTestCase(unittest.TestCase):
    def setUp(self):
        # Also guard constructors captured in HandControl's default arguments.
        for cls in (hc.ServoOutput, hc.HandTracker):
            guard = patch.object(
                cls, "__init__", side_effect=AssertionError("Real constructor forbidden")
            )
            self.addCleanup(guard.stop)
            guard.start()


class HandControlTests(HardwareFreeTestCase):
    def setUp(self):
        super().setUp()
        self.clock = FakeClock()
        self.tracker = FakeTracker()
        self.output = FakeOutput()
        self.tracker_factory = Mock(return_value=self.tracker)
        self.output_factory = Mock(return_value=self.output)
        self.control = hc.HandControl(
            tracker_factory=self.tracker_factory,
            output_factory=self.output_factory,
            clock=self.clock,
        )
        self.frame = object()  # Deliberately not a camera frame or NumPy array.

    def track(self, frames=3, orientation="rotate"):
        self.control.command("track", "owner", orientation=orientation)
        for _ in range(frames):
            self.control.process(self.frame)

    def arm(self):
        self.track()
        self.control.command("copy", "owner", confirmed=True)

    def start_copying(self):
        self.arm()
        self.control.process(self.frame)
        self.assertEqual(len(self.output.moves), 1)

    def assert_disarmed(self, message):
        status = self.control.status()
        self.assertEqual(status["mode"], "preview")
        self.assertIsNone(self.control.owner)
        self.assertFalse(status["hand_detected"])
        self.assertIsNone(status["curls"])
        self.assertEqual(self.control.stable, 0)
        self.assertIn(message, status["message"])
        before = len(self.output.moves)
        self.assertIs(self.control.process(self.frame), self.frame)
        self.assertEqual(len(self.output.moves), before)

    def test_preview_default_never_initializes_factories(self):
        for control in (self.control, hc.HandControl(clock=self.clock)):
            self.assertEqual(control.status()["mode"], "preview")
            self.assertFalse(control.status()["hardware_connected"])
            self.assertIs(control.process(self.frame), self.frame)
            self.clock.advance(10)
            control.watchdog()
            control.close()
        self.tracker_factory.assert_not_called()
        self.output_factory.assert_not_called()

    def manual(self):
        return self.control.command("manual", "owner", confirmed=True)

    def finger(self, finger=0, curl=0.5, **overrides):
        options = dict(confirmed=True, finger=finger, curl=curl,
                       revision=self.control.generation)
        options.update(overrides)
        return self.control.command("finger", "owner", **options)

    def test_manual_enable_does_not_initialize_hardware_or_tracking(self):
        with self.assertRaisesRegex(ValueError, "Confirm"):
            self.control.command("manual", "owner")
        self.manual()
        for _ in range(3):
            self.assertIs(self.control.process(self.frame), self.frame)
        self.assertEqual(self.control.status()["manual_curls"], [None] * 5)
        self.tracker_factory.assert_not_called()
        self.output_factory.assert_not_called()

    def test_manual_targets_are_independent_and_do_not_need_landmarks(self):
        self.manual()
        self.finger(2, 0.37)
        self.control.process(self.frame)
        self.assertEqual(self.output.moves[-1][0], [None, None, 0.37, None, None])
        self.finger(4, 1)
        self.control.process(self.frame)
        self.assertEqual(self.output.moves[-1][0], [None, None, 0.37, None, 1])
        self.finger(2, 0)
        self.control.process(self.frame)
        self.assertEqual(self.output.moves[-1][0], [None, None, 0, None, 1])
        for _ in range(4):
            self.clock.advance(0.5)
            self.control.process(self.frame)
        self.assertEqual(self.control.mode, "manual")
        self.tracker_factory.assert_not_called()

    def test_manual_rejects_invalid_targets_without_mutating_state(self):
        self.manual()
        for options in (
            {"finger": -1}, {"finger": 5}, {"finger": True}, {"finger": 1.0},
            {"finger": "Thumb"}, {"finger": None}, {"finger": []},
            {"curl": -0.01}, {"curl": 1.01}, {"curl": True}, {"curl": "0.5"},
            {"curl": None}, {"curl": []}, {"curl": float("nan")},
            {"curl": float("inf")}, {"curl": -float("inf")},
            {"confirmed": False}, {"revision": None}, {"revision": True},
        ):
            with self.subTest(options=options):
                before = self.control.status()
                with self.assertRaises(ValueError):
                    self.finger(**options)
                self.assertEqual(self.control.status(), before)
        self.output_factory.assert_not_called()

    def test_manual_all_fingers_open_and_curve(self):
        self.manual()
        self.finger("all", 1)
        self.assertEqual(self.control.status()["manual_curls"], [1] * 5)
        self.control.process(self.frame)
        self.assertEqual(self.output.moves[-1][0], [1] * 5)
        self.finger("all", 0)
        self.control.process(self.frame)
        self.assertEqual(self.output.moves[-1][0], [0] * 5)
        for bad in ("ALL", "", "thumb"):
            with self.assertRaisesRegex(ValueError, "Finger must be"):
                self.finger(bad, 1)

    def test_close_curves_all_fingers_only_if_output_was_opened(self):
        self.control.close()
        self.output_factory.assert_not_called()
        self.assertFalse(hasattr(self.output, "parks"))
        control = hc.HandControl(tracker_factory=self.tracker_factory,
                                 output_factory=self.output_factory, clock=self.clock)
        control.command("manual", "owner", confirmed=True)
        control.command("finger", "owner", confirmed=True, finger=0, curl=0.2,
                        revision=control.generation)
        control.process(self.frame)
        control.close()
        self.assertEqual(self.output.parks, [[1.0] * 5])
        self.assertTrue(self.output.closed)

    def test_close_still_releases_port_if_park_fails(self):
        self.manual()
        self.finger()
        self.control.process(self.frame)
        self.output.park_error = RuntimeError("write failed")
        self.control.close()
        self.assertTrue(self.output.closed)

    def test_manual_requires_owner_confirmation_and_current_session(self):
        with self.assertRaisesRegex(ValueError, "Enable manual"):
            self.finger()
        self.manual()
        for action in ("manual", "finger", "track", "copy"):
            with self.assertRaisesRegex(ValueError, "Another browser"):
                self.control.command(action, "other", confirmed=True)
        old_revision = self.control.generation
        self.finger()
        with self.assertRaisesRegex(ValueError, "session changed"):
            self.finger(revision=old_revision)
        self.control.stop()
        self.manual()
        with self.assertRaisesRegex(ValueError, "session changed"):
            self.finger(revision=old_revision)
        self.output_factory.assert_not_called()

    def test_mode_transitions_require_stopping_manual_first(self):
        self.track()
        with self.assertRaisesRegex(ValueError, "Stop movement"):
            self.manual()
        self.control.stop()
        self.manual()
        for action in ("manual", "track", "copy"):
            with self.assertRaisesRegex(ValueError, "Stop"):
                self.control.command(action, "owner", confirmed=True)

    def test_manual_stop_clears_targets_and_rearm_does_not_replay(self):
        self.manual()
        self.finger()
        self.control.process(self.frame)
        self.control.command("stop", "other")
        self.assert_disarmed("Stopped sending targets")
        self.assertEqual(self.control.status()["manual_curls"], [None] * 5)
        self.manual()
        self.control.process(self.frame)
        self.assertEqual(len(self.output.moves), 1)
        self.assertEqual(self.output.begins, 1)

    def test_manual_camera_stall_and_late_target_disarm(self):
        self.manual()
        self.finger()
        self.control.process(self.frame)
        self.clock.advance(0.800001)
        with self.assertRaisesRegex(ValueError, "Enable manual"):
            self.finger()
        self.assert_disarmed("Camera stalled")

    def test_manual_browser_timeout_disarms_even_with_fresh_frames(self):
        self.manual()
        self.finger()
        for _ in range(int(hc.BROWSER_TIMEOUT * 2)):
            self.clock.advance(0.5)
            self.control.process(self.frame)
        self.assertEqual(self.control.mode, "manual")
        self.clock.advance(0.000001)
        self.control.watchdog()
        self.assert_disarmed("Browser disconnected")

    def test_manual_slow_output_open_and_write_errors_disarm(self):
        self.manual()
        self.finger()

        def delayed_factory():
            self.clock.advance(0.800001)
            return self.output

        self.output_factory.side_effect = delayed_factory
        self.control.process(self.frame)
        self.assert_disarmed("Camera stalled")
        self.assertEqual(self.output.moves, [])
        self.manual()
        self.finger()
        self.output.error = RuntimeError("manual write failed")
        self.control.process(self.frame)
        self.assert_disarmed("manual write failed")

    def test_track_is_lazy_and_never_initializes_output(self):
        self.control.command("track", "owner")
        self.tracker_factory.assert_not_called()
        for _ in range(5):
            self.assertIs(self.control.process(self.frame), self.tracker.image)
        self.tracker_factory.assert_called_once_with()
        self.output_factory.assert_not_called()
        self.assertTrue(self.control.status()["hand_detected"])
        self.assertEqual(self.control.status()["mode"], "track")
        self.assertEqual(self.output.moves, [])

    def test_copy_requires_tracking_confirmation_and_three_stable_frames(self):
        with self.assertRaisesRegex(ValueError, "Preview tracking first"):
            self.control.command("copy", "owner", confirmed=True)
        self.track(frames=0)
        for frames in range(3):
            with self.subTest(stable_frames=frames):
                with self.assertRaisesRegex(ValueError, "Preview tracking first"):
                    self.control.command("copy", "owner", confirmed=True)
                self.output_factory.assert_not_called()
                self.control.process(self.frame)
        with self.assertRaisesRegex(ValueError, "Confirm"):
            self.control.command("copy", "owner")
        self.control.command("copy", "owner", confirmed=True)
        self.assertEqual(self.control.mode, "copy")
        self.output_factory.assert_not_called()
        self.assertEqual(self.output.moves, [])
        self.control.process(self.frame)
        self.output_factory.assert_called_once_with()
        self.assertEqual(self.output.moves, [([0.0] * 5, self.clock())])
        self.assertEqual(self.control.status()["pulses"], [1500] * 5)

    def test_copy_rejects_stale_preview(self):
        self.track()
        self.clock.advance(0.600001)
        with self.assertRaisesRegex(ValueError, "Preview tracking first"):
            self.control.command("copy", "owner", confirmed=True)
        self.output_factory.assert_not_called()

    def test_status_reports_per_client_ownership_and_stable_readiness(self):
        self.track(frames=2)
        status = self.control.command("heartbeat", "owner")
        self.assertTrue(status["session_owned"])
        self.assertFalse(status["copy_ready"])
        self.control.process(self.frame)
        status = self.control.command("heartbeat", "owner")
        self.assertTrue(status["copy_ready"])
        self.assertFalse(self.control.command("heartbeat", "other")["session_owned"])
        self.assertFalse(self.control.status()["session_owned"])
        self.clock.advance(0.600001)
        self.assertFalse(self.control.status("owner")["copy_ready"])

    def test_revision_increases_and_stop_clears_ownership(self):
        before = self.control.status()["revision"]
        self.track()
        started = self.control.command("heartbeat", "owner")
        self.assertGreater(started["revision"], before)
        self.assertTrue(started["session_owned"])
        stopped = self.control.command("stop", "owner")
        self.assertGreater(stopped["revision"], started["revision"])
        self.assertFalse(stopped["session_owned"])
        self.assertFalse(stopped["copy_ready"])

    def test_smoothing_uses_65_percent_old_and_35_percent_new(self):
        self.start_copying()
        self.tracker.curls = [1.0, 0.8, 0.6, 0.4, 0.2]
        self.control.process(self.frame)
        first = [0.35 * value for value in self.tracker.curls]
        for actual, expected in zip(self.control.curls, first):
            self.assertAlmostEqual(actual, expected)
        self.control.process(self.frame)
        expected = [0.65 * old + 0.35 * new
                    for old, new in zip(first, self.tracker.curls)]
        for actual, target in zip(self.output.moves[-1][0], expected):
            self.assertAlmostEqual(actual, target)

    def test_stop_inhibits_output_and_rearming_reuses_output_with_begin(self):
        self.start_copying()
        generation = self.control.generation
        self.control.stop()
        self.assertGreater(self.control.generation, generation)
        self.assert_disarmed("Stopped sending targets")
        self.assertEqual(len(self.output.moves), 1)
        self.arm()
        self.assertEqual(self.output.begins, 1)
        self.assertEqual(len(self.output.moves), 1)
        self.control.process(self.frame)
        self.assertEqual(len(self.output.moves), 2)
        self.output_factory.assert_called_once_with()

    def test_stop_command_from_another_client_is_always_allowed(self):
        self.start_copying()
        self.control.command("stop", "other")
        self.assert_disarmed("Stopped sending targets")

    def test_loss_pauses_immediately_and_disarms_after_point_six_seconds(self):
        self.start_copying()
        self.tracker.curls = None
        self.tracker.count = 0
        self.clock.advance(0.3)
        self.control.process(self.frame)
        self.assertEqual(self.control.mode, "copy")
        self.assertFalse(self.control.detected)
        self.assertIsNone(self.control.curls)
        self.assertEqual(self.control.stable, 0)
        self.assertEqual(len(self.output.moves), 1)
        self.clock.advance(0.3)
        self.control.watchdog()
        self.assertEqual(self.control.mode, "copy")
        self.clock.advance(0.000001)
        self.control.watchdog()
        self.assert_disarmed("Hand tracking lost")

    def test_brief_loss_requires_three_new_stable_frames_and_resets_smoothing(self):
        self.start_copying()
        self.tracker.curls = None
        self.tracker.count = 2
        self.control.process(self.frame)
        self.assertIn("exactly one hand", self.control.message)
        self.tracker.curls = [1.0] * 5
        self.tracker.count = 1
        for count in (1, 2):
            self.control.process(self.frame)
            self.assertEqual(self.control.stable, count)
            self.assertEqual(len(self.output.moves), 1)
        self.control.process(self.frame)
        self.assertEqual(len(self.output.moves), 2)
        self.assertEqual(self.output.moves[-1][0], [1.0] * 5)

    def test_watchdog_heartbeat_expires_strictly_after_eight_seconds(self):
        self.track()
        self.clock.advance(hc.BROWSER_TIMEOUT)
        self.control.watchdog()
        self.assertEqual(self.control.mode, "track")
        self.clock.advance(0.000001)
        self.control.watchdog()
        self.assert_disarmed("Browser disconnected")

    def test_only_owner_heartbeat_refreshes_lease(self):
        self.track()
        self.clock.advance(2)
        self.control.command("heartbeat", "other")
        self.assertEqual(self.control.heartbeat_at, 0)
        self.control.command("heartbeat", "owner")
        self.assertEqual(self.control.heartbeat_at, 2)
        self.clock.advance(hc.BROWSER_TIMEOUT - 1)
        self.control.watchdog()
        self.assertEqual(self.control.mode, "track")
        self.clock.advance(1.000001)
        self.control.watchdog()
        self.assert_disarmed("Browser disconnected")

    def test_copy_watchdog_heartbeat_disarms_even_with_fresh_frames(self):
        self.start_copying()
        for _ in range(int(hc.BROWSER_TIMEOUT * 2)):
            self.clock.advance(0.5)
            self.control.process(self.frame)
        self.assertEqual(self.control.mode, "copy")
        self.clock.advance(0.000001)
        self.control.watchdog()
        self.assert_disarmed("Browser disconnected")

    def test_delayed_heartbeat_does_not_stop_fresh_hand_copying_at_three_seconds(self):
        self.start_copying()
        for _ in range(8):
            self.clock.advance(0.5)
            self.control.process(self.frame)
        self.assertEqual(self.control.mode, "copy")
        self.control.command("heartbeat", "owner")
        self.assertEqual(self.control.heartbeat_at, 4)

    def test_late_heartbeat_cannot_revive_expired_session(self):
        self.track()
        self.clock.advance(hc.BROWSER_TIMEOUT + 0.1)
        status = self.control.command("heartbeat", "owner")
        self.assertEqual(status["mode"], "preview")
        self.assertFalse(status["session_owned"])
        self.assertIn("no heartbeat", status["last_stop"])

    def test_page_hidden_stop_does_not_erase_watchdog_cause(self):
        self.start_copying()
        self.clock.advance(0.7)
        self.control.watchdog()
        original = self.control.status()["last_stop"]
        self.assertIn("Hand tracking lost", original)
        status = self.control.command("stop", "owner", stop_reason="hidden")
        self.assertEqual(status["last_stop"], original)

    def test_page_hidden_stop_has_specific_reason(self):
        self.track()
        status = self.control.command("stop", "owner", stop_reason="hidden")
        self.assertIn("tab became hidden", status["last_stop"])
        self.assertEqual(status["mode"], "preview")

    def test_stale_frame_over_point_eight_seconds_disarms(self):
        self.start_copying()
        self.clock.advance(0.800001)
        self.control.command("heartbeat", "owner")
        self.control.watchdog()
        self.assert_disarmed("Camera stalled")
        self.assertEqual(len(self.output.moves), 1)

    def test_ownership_conflicts_do_not_mutate_session(self):
        self.track()
        before = (self.control.status(), self.control.generation, self.control.owner)
        for action in ("track", "copy"):
            with self.subTest(action=action):
                with self.assertRaisesRegex(ValueError, "Another browser"):
                    self.control.command(action, "other", confirmed=True)
                self.assertEqual(
                    (self.control.status(), self.control.generation, self.control.owner),
                    before,
                )
        self.output_factory.assert_not_called()

    def test_late_inference_after_stop_is_discarded(self):
        self.arm()
        # Deterministic interleaving: stop after inference starts, before it returns.
        self.tracker.during_process = self.control.stop
        self.assertIs(self.control.process(self.frame), self.frame)
        self.assert_disarmed("Stopped sending targets")
        self.output_factory.assert_not_called()
        self.assertEqual(self.output.moves, [])

    def test_late_inference_cannot_write_to_existing_output_after_stop(self):
        self.start_copying()
        self.tracker.during_process = lambda: self.control.command("stop", "other")
        self.assertIs(self.control.process(self.frame), self.frame)
        self.assert_disarmed("Stopped sending targets")
        self.assertEqual(len(self.output.moves), 1)

    def test_slow_inference_disarms(self):
        self.track(frames=0)
        self.tracker.during_process = lambda: self.clock.advance(0.600001)
        self.assertIs(self.control.process(self.frame), self.tracker.image)
        self.assert_disarmed("Tracking is too slow")
        self.output_factory.assert_not_called()

    def test_slow_output_initialization_rechecks_watchdog_before_move(self):
        self.arm()

        def delayed_factory():
            self.clock.advance(0.800001)
            return self.output

        self.output_factory.side_effect = delayed_factory
        self.control.process(self.frame)
        self.assert_disarmed("Camera stalled")
        self.assertEqual(self.output.moves, [])

    def test_tracker_factory_error_disarms(self):
        self.track(frames=0)
        self.tracker_factory.side_effect = RuntimeError("tracker initialization failed")
        self.assertIs(self.control.process(self.frame), self.frame)
        self.assert_disarmed("tracker initialization failed")
        self.output_factory.assert_not_called()

    def test_tracker_inference_error_disarms(self):
        self.start_copying()
        self.tracker.error = RuntimeError("inference failed")
        self.assertIs(self.control.process(self.frame), self.frame)
        self.assert_disarmed("inference failed")
        self.assertEqual(len(self.output.moves), 1)

    def test_output_factory_error_disarms(self):
        self.arm()
        self.output_factory.side_effect = RuntimeError("UART ownership conflict")
        self.assertIs(self.control.process(self.frame), self.frame)
        self.assert_disarmed("UART ownership conflict")
        self.assertEqual(self.output.moves, [])

    def test_output_move_error_disarms(self):
        self.arm()
        self.output.error = RuntimeError("fake write failed")
        self.assertIs(self.control.process(self.frame), self.frame)
        self.assert_disarmed("fake write failed")
        self.assertEqual(self.output.moves, [])

    def test_supported_orientations_are_passed_to_tracker(self):
        for orientation in ("rotate", "normal", "vertical", "horizontal"):
            with self.subTest(orientation=orientation):
                self.track(orientation=orientation)
                self.assertEqual(self.tracker.calls[-1], (self.frame, orientation))
                self.control.command("copy", "owner", orientation, confirmed=True)
                self.assertEqual(self.control.mode, "copy")
                self.control.stop()
        self.output_factory.assert_not_called()

    def test_unknown_orientation_rejected_without_state_change(self):
        self.track()
        before = (self.control.status(), self.control.generation, self.control.orientation)
        for action in ("track", "copy"):
            with self.subTest(action=action):
                with self.assertRaisesRegex(ValueError, "Unknown camera orientation"):
                    self.control.command(action, "owner", "sideways", confirmed=True)
                self.assertEqual(
                    (self.control.status(), self.control.generation, self.control.orientation),
                    before,
                )

    def test_copy_orientation_must_match_preview(self):
        self.track(orientation="normal")
        with self.assertRaisesRegex(ValueError, "Preview tracking first"):
            self.control.command("copy", "owner", "horizontal", confirmed=True)
        self.assertEqual(self.control.orientation, "normal")
        self.assertEqual(self.control.mode, "track")
        self.output_factory.assert_not_called()

    def test_unknown_action_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown feature action"):
            self.control.command("invalid", "owner")
        self.assertEqual(self.control.mode, "preview")

    def test_speed_changes_only_when_stopped_and_does_not_initialize_hardware(self):
        status = self.control.command("speed", "owner", speed=2, revision=0)
        self.assertEqual(status["speed"], 2)
        self.assertEqual(status["mode"], "preview")
        self.output_factory.assert_not_called()
        self.start_copying()
        self.assertEqual(self.output.speed, 2)
        with self.assertRaisesRegex(ValueError, "Stop movement"):
            self.control.command("speed", "owner", speed=0.5, revision=self.control.generation)
        self.assertEqual(self.control.speed, 2)

    def test_invalid_and_stale_speed_settings_are_rejected(self):
        for value in (0, 0.24, 2.01, float("nan"), float("inf"), True, "2", None):
            with self.subTest(speed=value), self.assertRaises(ValueError):
                self.control.command("speed", "owner", speed=value, revision=0)
        self.control.command("speed", "owner", speed=0.25, revision=0)
        with self.assertRaisesRegex(ValueError, "Session changed"):
            self.control.command("speed", "owner", speed=2, revision=0)
        self.assertEqual(self.control.speed, 0.25)
        self.output_factory.assert_not_called()

    def test_close_releases_only_fakes_and_inhibits_further_output(self):
        self.start_copying()
        self.control.close()
        self.assertTrue(self.tracker.closed)
        self.assertTrue(self.output.closed)
        self.assert_disarmed("Application shutting down")


def synthetic_points(right_angles=False):
    """Five independent four-joint chains plus the unused wrist landmark."""
    chain = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0)) if right_angles else (
        (0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)
    )
    return [(0, 0, 0)] + [
        (x, y + finger * 4, z) for finger in range(5) for x, y, z in chain
    ]


class FingerCurlsTests(unittest.TestCase):
    def test_straight_joints_are_open(self):
        self.assertEqual(hc.finger_curls(synthetic_points()), [0.0] * 5)

    def test_right_angle_joints_are_curled(self):
        self.assertEqual(hc.finger_curls(synthetic_points(True)), [1.0] * 5)

    def test_one_bent_joint_averages_to_half_curl(self):
        points = synthetic_points()
        points[1:5] = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0)]
        self.assertEqual(hc.finger_curls(points), [0.5, 0, 0, 0, 0])

    def test_translation_and_scale_do_not_change_curls(self):
        points = [(2 * x + 7, 2 * y - 9, 2 * z + 4)
                  for x, y, z in synthetic_points(True)]
        self.assertEqual(hc.finger_curls(points), [1.0] * 5)

    def test_invalid_landmark_counts_rejected(self):
        for points in ([], synthetic_points()[:-1], synthetic_points() + [(1, 2, 3)]):
            with self.subTest(count=len(points)):
                with self.assertRaisesRegex(ValueError, "Invalid hand landmarks"):
                    hc.finger_curls(points)

    def test_nonfinite_coordinates_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            for index in (0, 10, 20):
                with self.subTest(value=value, index=index):
                    points = synthetic_points()
                    points[index] = (value, 0, 0)
                    with self.assertRaisesRegex(ValueError, "Invalid hand landmarks"):
                        hc.finger_curls(points)

    def test_degenerate_joint_rejected(self):
        points = synthetic_points()
        points[2] = points[1]
        with self.assertRaisesRegex(ValueError, "Degenerate hand landmarks"):
            hc.finger_curls(points)

    def test_two_dimensional_landmarks_raise_valueerror_not_indexerror(self):
        with self.assertRaises(ValueError):
            hc.finger_curls([point[:2] for point in synthetic_points()])

    def test_four_dimensional_landmarks_are_rejected(self):
        with self.assertRaises(ValueError):
            hc.finger_curls([point + (0,) for point in synthetic_points()])


class FakeBoard:
    def __init__(self):
        self.writes = []

    def pwm_servo_set_position(self, duration, positions):
        self.writes.append((duration, [list(position) for position in positions]))


class ServoOutputTests(HardwareFreeTestCase):
    def setUp(self):
        super().setUp()
        # Intentionally bypass __init__: no endpoints, fuser, SDK, or serial port.
        self.output = hc.ServoOutput.__new__(hc.ServoOutput)
        self.output.opened = [600, 2400, 1000, 2000, 1500]
        self.output.closed = [2400, 600, 2000, 1000, 1800]
        self.output.board = FakeBoard()
        self.output.last = None
        self.output.next_at = 0.0
        self.clock = FakeClock()

    def move(self, curls):
        return self.output.move(curls, self.clock())

    def assert_safe_writes(self):
        for _, positions in self.output.board.writes:
            self.assertEqual([servo_id for servo_id, _ in positions], [1, 2, 3, 4, 5])
            for _, pulse in positions:
                self.assertIsInstance(pulse, int)
                self.assertGreaterEqual(pulse, 600)
                self.assertLessEqual(pulse, 2400)

    def test_first_move_interpolates_and_uses_one_point_two_seconds(self):
        result = self.move([0, 0.25, 0.5, 0.75, 1])
        self.assertEqual(result, [600, 1950, 1500, 1250, 1800])
        self.assertEqual(self.output.board.writes, [
            (1.2, [[1, 600], [2, 1950], [3, 1500], [4, 1250], [5, 1800]])
        ])
        self.assertEqual(self.output.next_at, 1.2)
        self.assert_safe_writes()

    def test_speed_scales_duration_and_spacing_but_not_step_or_first_move(self):
        for speed in (0.25, 0.5, 1, 1.5, 2):
            with self.subTest(speed=speed):
                self.output.begin()
                self.output.speed = speed
                self.clock.now = 0
                initial = self.move([0] * 5)
                self.assertEqual(self.output.board.writes[-1][0], 1.2)
                self.clock.now = 1.2
                target = self.move([1] * 5)
                self.assertAlmostEqual(self.output.board.writes[-1][0], 0.15 / speed)
                self.assertAlmostEqual(self.output.next_at, 1.2 + 0.15 / speed)
                for old, new in zip(initial, target):
                    self.assertLessEqual(abs(new - old), 60)
                count = len(self.output.board.writes)
                self.clock.now = self.output.next_at - 0.000001
                self.move([1] * 5)
                self.assertEqual(len(self.output.board.writes), count)
                self.assert_safe_writes()

    def test_park_moves_all_fingers_to_closed_in_one_smooth_write(self):
        waits = []
        result = self.output.park([1.0] * 5, sleep=waits.append)
        self.assertEqual(result, self.output.closed)
        self.assertEqual(self.output.board.writes[-1],
                         (hc.PARK_DURATION, [[1, 2400], [2, 600], [3, 2000], [4, 1000], [5, 1800]]))
        self.assertEqual(waits, [hc.PARK_DURATION])
        self.assert_safe_writes()

    def test_unselected_fingers_and_wrist_are_not_written(self):
        self.assertIsNone(self.move([None] * 5))
        self.assertEqual(self.output.board.writes, [])
        self.assertEqual(self.move([None, 0.25, None, None, None]),
                         [None, 1950, None, None, None])
        self.assertEqual(self.output.board.writes, [(1.2, [[2, 1950]])])
        self.clock.now = 1.2
        self.move([None, 1, None, None, None])
        self.assertEqual(self.output.board.writes[-1], (0.15, [[2, 1890]]))
        self.clock.now = self.output.next_at
        self.move([None, 1, None, 0.5, None])
        self.assertEqual(self.output.board.writes[-1], (1.2, [[2, 1830], [4, 1500]]))

    def test_manual_target_converges_under_existing_rate_and_slew_limits(self):
        self.move([None, None, 0, None, None])
        for _ in range(20):
            before = self.output.last[2]
            count = len(self.output.board.writes)
            self.clock.now = self.output.next_at - 0.000001
            self.move([None, None, 1, None, None])
            self.assertEqual(len(self.output.board.writes), count)
            self.clock.now = self.output.next_at
            result = self.move([None, None, 1, None, None])
            self.assertLessEqual(abs(result[2] - before), 60)
            self.assertEqual(self.output.board.writes[-1][0], 0.15)
            self.assertEqual([pair[0] for pair in self.output.board.writes[-1][1]], [3])
        self.assertEqual(self.output.last, [None, None, 2000, None, None])

    def test_no_premature_writes_and_subsequent_duration_point_fifteen(self):
        initial = self.move([0] * 5)
        self.clock.now = self.output.next_at - 0.000001
        self.assertEqual(self.move([1] * 5), initial)
        self.assertEqual(len(self.output.board.writes), 1)
        self.clock.now = self.output.next_at
        second = self.move([1] * 5)
        self.assertEqual(second, [660, 2340, 1060, 1940, 1560])
        self.assertEqual(self.output.board.writes[-1][0], 0.15)
        self.assertAlmostEqual(self.output.next_at, 1.35)
        self.clock.now = self.output.next_at - 0.000001
        self.assertEqual(self.move([0] * 5), second)
        self.assertEqual(len(self.output.board.writes), 2)
        self.clock.now = self.output.next_at
        self.move([0] * 5)
        self.assertEqual(len(self.output.board.writes), 3)
        self.assert_safe_writes()

    def test_all_subsequent_steps_are_at_most_sixty_in_both_directions(self):
        previous = self.move([0] * 5)
        for value in [1] * 35 + [0] * 35:
            self.clock.now = self.output.next_at
            current = self.move([value] * 5)
            for old, new in zip(previous, current):
                self.assertLessEqual(abs(new - old), 60)
            self.assertEqual(self.output.board.writes[-1][0], 0.15)
            previous = current
        self.assertEqual(previous, self.output.opened)
        self.assert_safe_writes()

    def test_out_of_range_targets_are_clamped(self):
        self.assertEqual(self.move([-10, -10, 10, 10, 10]), [600, 2400, 2400, 600, 2400])
        self.assert_safe_writes()

    def test_begin_resets_ramp_without_writing(self):
        self.move([0] * 5)
        self.output.begin()
        self.assertIsNone(self.output.last)
        self.assertEqual(self.output.next_at, 0)
        self.assertEqual(len(self.output.board.writes), 1)
        self.assertEqual(self.move([1] * 5), self.output.closed)
        self.assertEqual(self.output.board.writes[-1][0], 1.2)
        self.assert_safe_writes()


@unittest.skipIf(yaml is None, "Optional PyYAML is not installed")
class LoadEndpointsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="hand-control-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "config").mkdir()
        (self.root / "action_groups").mkdir()
        self.write_offsets([0] * 5)
        self.write_pose("15_5_12345", [1000] * 5)
        self.write_pose("0_0_0", [2000] * 5)

    def write_offsets(self, values):
        offsets = {str(i): value for i, value in enumerate(values, 1)}
        with (self.root / "config/deviation.yaml").open("w") as stream:
            yaml.safe_dump(offsets, stream)

    def write_pose(self, name, values, rows=None):
        # Include a deliberately invalid wrist value: only the five fingers count.
        if rows is None:
            rows = [(1, 500, *values, 99999)]
        with closing(sqlite3.connect(self.root / "action_groups" / (name + ".d6a"))) as db, db:
            db.execute("DROP TABLE IF EXISTS ActionGroup")
            db.execute("CREATE TABLE ActionGroup (id, duration, s1, s2, s3, s4, s5, wrist)")
            db.executemany("INSERT INTO ActionGroup VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def test_inversion_deviation_trimming_and_finger_only_selection(self):
        self.write_offsets([-100, 100, -25, 25, 0])
        self.write_pose("15_5_12345", [500, 2500, 1500, 1500, 1000])
        self.write_pose("0_0_0", [2500, 500, 2000, 2000, 2000])
        self.assertEqual(hc.load_endpoints(self.root), (
            [2400, 600, 1525, 1475, 2000], [600, 2400, 1025, 975, 1000]
        ))

    def test_last_row_is_selected_by_id_not_insertion_order(self):
        self.write_pose("15_5_12345", None, rows=[
            (9, 500, 1200, 1200, 1200, 1200, 1200, 99999),
            (1, 500, 1000, 1000, 1000, 1000, 1000, 99999),
        ])
        self.assertEqual(hc.load_endpoints(self.root), ([1800] * 5, [1000] * 5))

    def test_invalid_pose_values_rejected(self):
        for name in ("15_5_12345", "0_0_0"):
            for value in (499, 2501, float("inf"), -float("inf"), "NaN"):
                with self.subTest(name=name, value=value):
                    self.write_pose("15_5_12345", [1000] * 5)
                    self.write_pose("0_0_0", [2000] * 5)
                    self.write_pose(name, [1000, 1000, value, 1000, 1000])
                    with self.assertRaisesRegex(ValueError, "Vendor pose outside"):
                        hc.load_endpoints(self.root)

    def test_invalid_deviations_rejected(self):
        for value in (-101, 101, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                self.write_offsets([0, 0, value, 0, 0])
                with self.assertRaisesRegex(ValueError, "Vendor deviation outside"):
                    hc.load_endpoints(self.root)

    def test_empty_pose_rejected(self):
        self.write_pose("15_5_12345", None, rows=[])
        with self.assertRaisesRegex(ValueError, "Invalid vendor pose"):
            hc.load_endpoints(self.root)

    def test_pose_with_too_few_columns_rejected(self):
        path = self.root / "action_groups/15_5_12345.d6a"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("DROP TABLE ActionGroup")
            db.execute("CREATE TABLE ActionGroup (id, duration, s1)")
            db.execute("INSERT INTO ActionGroup VALUES (1, 500, 1000)")
        with self.assertRaisesRegex(ValueError, "Invalid vendor pose"):
            hc.load_endpoints(self.root)

    def test_insufficient_range_in_any_finger_rejected(self):
        self.write_pose("0_0_0", [2000, 2000, 1099, 2000, 2000])
        with self.assertRaisesRegex(ValueError, "usable motion range"):
            hc.load_endpoints(self.root)

    def test_range_of_exactly_one_hundred_is_accepted(self):
        self.write_pose("0_0_0", [1100] * 5)
        self.assertEqual(hc.load_endpoints(self.root), ([2000] * 5, [1900] * 5))

    def test_missing_database_is_not_created(self):
        path = self.root / "action_groups/0_0_0.d6a"
        path.unlink()
        with self.assertRaises(sqlite3.OperationalError):
            hc.load_endpoints(self.root)
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()