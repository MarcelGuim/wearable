"""Opt-in hand tracking and bounded PWM control for the installed uHand Pi.

Importing this module never opens the UART or moves the hand. Hardware is opened
only for explicitly armed copying or a confirmed manual finger target.
"""

from contextlib import closing
import math
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import time

from eeg_demo import DURATION as DEMO_DURATION, targets_at
from session_playback import DURATION as SESSION_DURATION, sample_at
from travel_limits import load_limits, map_targets
from live_muse import MuseInput, USABLE_BANDS
from muse_recording import RECORDINGS, TimedRecording, latest_report
from muse_sensors import MotionSensors


FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
VENDOR_ROOT = Path("/home/pi/uhandpi")
ORIENTATIONS = ("rotate", "normal", "vertical", "horizontal")
BROWSER_TIMEOUT = 8.0
PARK_DURATION = 1.5
MUSE_MODES = ("muse", "bands", "gestures")
GESTURE_POSES = {"single": (1, 0, 0, 1, 1), "clench": (1, 1, 1, 1, 1)}
# Vendor left/right poses use 700/2300 around 1500 before inversion. Use a
# small sweep around center with one timed PWM command per phase.
WRIST_SWEEP = ((120, 1.2), (-120, .8), (0, .7))


def finger_curls(points):
    """Estimate 0=open .. 1=curled from 21 3D landmarks, not a medical measure."""
    def bend(a, b, c):
        u = [points[a][i] - points[b][i] for i in range(3)]
        v = [points[c][i] - points[b][i] for i in range(3)]
        denominator = math.sqrt(sum(x * x for x in u) * sum(x * x for x in v))
        if denominator < 1e-10:
            raise ValueError("Degenerate hand landmarks")
        cosine = max(-1.0, min(1.0, sum(x * y for x, y in zip(u, v)) / denominator))
        return (180.0 - math.degrees(math.acos(cosine))) / 90.0

    if (len(points) != 21 or any(len(p) != 3 for p in points)
            or any(not math.isfinite(x) for p in points for x in p)):
        raise ValueError("Invalid hand landmarks")
    curls = []
    for base in (1, 5, 9, 13, 17):
        value = (bend(base, base + 1, base + 2) + bend(base + 1, base + 2, base + 3)) / 2
        curls.append(max(0.0, min(1.0, value)))
    return curls


def load_endpoints(root=VENDOR_ROOT):
    """Read vendor poses, apply its inversion/deviation, and trim hard endpoints."""
    import yaml

    with (root / "config/deviation.yaml").open() as stream:
        offsets = yaml.safe_load(stream)

    def pose(name):
        path = root / "action_groups" / (name + ".d6a")
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT * FROM ActionGroup ORDER BY 1").fetchall()
        if not rows or len(rows[-1]) < 7:
            raise ValueError(f"Invalid vendor pose: {name}")
        pulses = []
        for index, value in enumerate(rows[-1][2:7], 1):
            offset = float(offsets[str(index)])
            value = float(value)
            if not math.isfinite(value) or not 500 <= value <= 2500:
                raise ValueError("Vendor pose outside expected 500..2500 range")
            if not math.isfinite(offset) or abs(offset) > 100:
                raise ValueError("Vendor deviation outside expected +/-100 range")
            pulses.append(round(max(600, min(2400, 3000 - value - offset))))
        return pulses

    opened, closed = pose("15_5_12345"), pose("0_0_0")
    if any(abs(a - b) < 100 for a, b in zip(opened, closed)):
        raise ValueError("Open/closed finger poses do not have a usable motion range")
    return opened, closed


class ServoOutput:
    """Use the vendor's PWM API, never its unrelated bus-servo stop command."""

    speed = 1.0
    writes = 0

    def __init__(self):
        self.opened, self.closed = load_endpoints()
        fuser = shutil.which("fuser")
        if not fuser:
            raise RuntimeError("Cannot check UART ownership: install the psmisc package (fuser).")
        result = subprocess.run([fuser, "/dev/ttyAMA0"], capture_output=True, timeout=3)
        if result.returncode == 0:
            raise RuntimeError("The robot UART is in use. Stop the Hiwonder controller/app "
                               "before copying; no services were stopped automatically.")
        if result.returncode != 1 or result.stderr.strip():
            raise RuntimeError("Unable to verify that the robot UART is available.")
        try:
            from common.ros_robot_controller_sdk import Board
        except ModuleNotFoundError:
            sys.path.insert(0, str(VENDOR_ROOT / "common_sdk"))
            from common.ros_robot_controller_sdk import Board
        self.board = Board(timeout=0.1)
        try:
            self.board.port.exclusive = True
            self.board.port.write_timeout = 0.2
        except Exception:
            self.board.port.close()
            raise
        self.last = None
        self.next_at = 0.0
        self.wrist_center = None

    def begin(self):
        # Current physical position is unknown; ease into the first target.
        self.last = None
        self.next_at = 0.0

    def move(self, curls, now):
        """Send bounded targets; None leaves an unselected finger untouched."""
        if now < self.next_at:
            return self.last
        target = [None if value is None else round(a + value * (b - a))
                  for a, b, value in zip(self.opened, self.closed, curls)]
        previous = self.last if self.last is not None else [None] * 5
        first_move = any(new is not None and old is None for old, new in zip(previous, target))
        target = [None if new is None else
                  max(600, min(2400, new if old is None else max(old - 60, min(old + 60, new))))
                  for old, new in zip(previous, target)]
        positions = [[i + 1, p] for i, p in enumerate(target) if p is not None]
        if not positions:
            return self.last
        duration = 1.2 if first_move else 0.15 / self.speed
        self.board.pwm_servo_set_position(duration, positions)
        self.writes += 1
        self.last, self.next_at = target, now + duration
        return target

    def park(self, curls, duration=PARK_DURATION, sleep=time.sleep):
        """Send one smooth all-finger shutdown move and wait for it to finish."""
        target = [max(600, min(2400, round(a + value * (b - a))))
                  for a, b, value in zip(self.opened, self.closed, curls)]
        self.board.pwm_servo_set_position(duration, [[i + 1, p] for i, p in enumerate(target)])
        self.last, self.next_at = target, 0.0
        sleep(duration)
        return target

    def move_wrist(self, offset, seconds):
        if self.wrist_center is None:
            import yaml
            with (VENDOR_ROOT / "config/deviation.yaml").open() as reader:
                deviation = float(yaml.safe_load(reader)["6"])
            if not math.isfinite(deviation) or abs(deviation) > 100:
                raise ValueError("Invalid wrist calibration.")
            self.wrist_center = 1500 - round(deviation)
        if (offset, seconds) not in WRIST_SWEEP:
            raise ValueError("Unknown wrist sweep step.")
        self.board.pwm_servo_set_position(seconds, [[6, self.wrist_center+offset]])
        self.writes += 1

    def reached_targets(self, curls):
        return self.last is not None and all(
            v is None or pulse == round(a+v*(b-a))
            for v, pulse, a, b in zip(curls, self.last, self.opened, self.closed))

    def close(self):
        self.board.port.close()


class HandTracker:
    def __init__(self, model_complexity=0):
        import cv2
        import mediapipe as mp

        if model_complexity not in (0, 1):
            raise ValueError("Hand model complexity must be 0 (lite) or 1 (full)")
        if not hasattr(mp, "solutions"):
            raise RuntimeError("This mode needs MediaPipe's solutions.hands API, as used "
                               "by the installed Hiwonder software. Use its Python environment.")
        self.cv2, self.mp = cv2, mp
        self.detector = mp.solutions.hands.Hands(
            max_num_hands=2, model_complexity=model_complexity,
            min_detection_confidence=0.65, min_tracking_confidence=0.65,
        )

    def process(self, frame, orientation):
        cv2 = self.cv2
        # Detect on the same upright view selected in the controlling browser.
        codes = {"rotate": -1, "vertical": 0, "horizontal": 1}
        image = cv2.flip(frame, codes[orientation]) if orientation in codes else frame.copy()
        result = self.detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        hands = result.multi_hand_landmarks or []
        curls = None
        if len(hands) == 1:
            hand = hands[0]
            world = getattr(result, "multi_hand_world_landmarks", None)
            if world:
                points = [(p.x, p.y, p.z) for p in world[0].landmark]
            else:
                height, width = image.shape[:2]
                points = [(p.x * width, p.y * height, p.z * width) for p in hand.landmark]
            try:
                curls = finger_curls(points)
            except ValueError:
                pass
            self.mp.solutions.drawing_utils.draw_landmarks(
                image, hand, self.mp.solutions.hands.HAND_CONNECTIONS
            )
        # Return to source orientation; browser rotation and zoom still work.
        if orientation in codes:
            image = cv2.flip(image, codes[orientation])
        return image, curls, len(hands)

    def close(self):
        self.detector.close()


class HandControl:
    """Serializes commands, rejects stale inference, and expires browser leases."""

    def __init__(self, tracker_factory=HandTracker, output_factory=ServoOutput, clock=time.monotonic,
                 muse_factory=MuseInput, recording_root=RECORDINGS):
        self.lock = threading.RLock()
        self.clock = clock
        self.tracker_factory, self.output_factory = tracker_factory, output_factory
        self.tracker = self.output = None
        self.muse_factory = muse_factory
        self.recording_root = recording_root
        self.timed = None
        self.last_report = latest_report(recording_root)
        self.muse = None
        self.muse_connection = {"status": "not_connected", "detail": "Not connected."}
        self.muse_physical = False
        self.wrist_step = None
        self.wrist_due = 0.
        self.turn_control = self.pulse_control = False
        self.wave_wrist = None
        self.gesture_hold = False
        self.gesture_writes = 0
        self.gesture_pose = self.gesture_sent = None
        self.muse_finger = 1
        self.muse_limits = None
        self.muse_bent = False
        self.mode = "preview"
        self.owner = None
        self.orientation = "rotate"
        self.generation = 0
        self.heartbeat_at = self.frame_at = self.seen_at = 0.0
        self.stable = 0
        self.curls = None
        self.manual_curls = [None] * 5
        self.pulses = None
        self.detected = False
        self.last_stop = None
        self.demo_started = None
        self.demo_elapsed = 0.0
        self.demo_physical = False
        self.session_started = None
        self.session_elapsed = 0.0
        self.session_physical = False
        self.session_limits = None
        self.session_quality_ok = False
        self.session_reason = ""
        self.park_on_close = True
        self.muse_interruptions = 0
        self.speed = 1.0
        self.message = "Ready. Choose a control mode or start a Muse session."

    def status(self, client=None):
        with self.lock:
            ready = (self.mode == "track" and self.detected and self.stable >= 3
                     and self.clock() - self.seen_at <= 0.6)
            detector = self.muse.detector if self.muse is not None else None
            bands = self.muse.bands if self.mode == "bands" else None
            gesture = self.muse.gesture if self.mode == "gestures" else None
            return {"mode": self.mode, "message": self.message,
                    "timed": self.timed.status() if self.timed else None,
                    "muse_report": self.last_report, "owner_available": self.owner is None,
                    "muse": {"physical": self.muse_physical, "finger": self.muse_finger,
                             "ready": (gesture.ready and self.muse.connection_status == "connected" if gesture else
                                       bands.drive is not None if bands else detector.threshold is not None and detector.quiet >= 5),
                             "gesture": {"last": gesture.last, "count": gesture.count,
                                         "calibrated": gesture.thresholds is not None, "held": self.gesture_hold,
                                         "personal": gesture.pattern is not None,
                                         "training": gesture.calibration.status() if gesture.calibration else None,
                                         "writes": self.gesture_writes, "sent": self.gesture_sent} if gesture else None,
                             "bands": {"change_db": bands.change_db, "drive": bands.drive,
                                       "engagement": bands.engagement if self.muse.connection_status in USABLE_BANDS else None,
                                       "slow_fast_ratio": bands.slow_fast_ratio if self.muse.connection_status in USABLE_BANDS else None} if bands else None,
                             "motion": self.muse.motion.snapshot(self.clock()) if bands and isinstance(getattr(self.muse, "motion", None), MotionSensors) else None,
                             "turn_control": self.turn_control, "pulse_control": self.pulse_control,
                             "events": detector.events, "level": round(detector.level, 1),
                             "threshold": detector.threshold, "channels": detector.channels,
                             "device": self.muse.device, "trace": list(detector.trace),
                             "samples": self.muse.samples, "packet_gaps": self.muse.gaps,
                             "retries": self.muse.retries, "last_issue": self.muse.last_issue,
                             "connection_status": getattr(self.muse, "connection_status", "waiting"),
                             "connection_detail": getattr(self.muse, "connection_detail", "Waiting for Muse samples...")} if detector is not None else None,
                    "hand_detected": self.detected, "curls": self.curls,
                    "manual_curls": list(self.manual_curls),
                    "pulses": self.pulses, "hardware_connected": self.output is not None,
                    "session_owned": client is not None and client == self.owner,
                    "copy_ready": ready, "revision": self.generation,
                    "last_stop": self.last_stop, "browser_timeout": BROWSER_TIMEOUT,
                    "demo_elapsed": self.demo_elapsed, "demo_physical": self.demo_physical,
                    "session_elapsed": self.session_elapsed, "session_physical": self.session_physical,
                    "session_quality_ok": self.session_quality_ok, "session_reason": self.session_reason,
                    "muse_connection": dict(self.muse_connection),
                    "speed": self.speed,
                    "heartbeat_age": round(self.clock() - self.heartbeat_at, 2)
                    if self.owner is not None else None}

    def _stop(self, message):
        if self.timed:
            try:
                self.last_report = self.timed.finish(self.muse, message)
            except OSError as error:
                message = f"Recording storage error. {error}"
                self.last_report = {**self.timed.status(), "phase": "storage_error", "reason": message}
            finally:
                if self.timed.file:
                    self.timed.file.close()
                self.timed = None
                if self.output:
                    self.output.board.enable_reception(False)
        # A later page-hide/Stop request must not overwrite the actual watchdog error.
        if self.mode != "preview" or self.last_stop is None:
            self.last_stop = message
            print(f"[hand control] {message}", flush=True)
        self.mode, self.owner = "preview", None
        if self.muse is not None:
            if self.muse.connection_status == "disconnected":
                self.muse_connection = {"status": "disconnected", "detail": self.muse.connection_detail}
            else:
                self.muse_connection = {"status": "not_connected", "detail": "Muse preview stopped."}
            self.muse.close()
            self.muse = None
        self.muse_physical = False
        self.wrist_step = None
        self.generation += 1
        self.stable, self.detected, self.curls = 0, False, None
        self.manual_curls = [None] * 5
        self.demo_started = None
        self.session_started = None
        self.message = message

    def stop(self, message="Stopped sending targets. Servos may finish their last move and hold."):
        with self.lock:
            self._stop(message)

    def command(self, action, client, orientation="rotate", confirmed=False, stop_reason="user",
                finger=None, curl=None, revision=None, speed=None, duration=None,
                turn_control=False, pulse_control=False):
        with self.lock:
            now = self.clock()
            new_recording = None
            if action == "timed_start":
                new_recording = TimedRecording(duration, self.recording_root, self.clock)
                if self.mode == "bands" and self.owner == client and not self.muse_physical and not self.timed:
                    if type(revision) is not int or revision != self.generation:
                        raise ValueError("Session changed. Refresh the live Muse status.")
                    self.timed = new_recording
                    self.heartbeat_at = now
                    self.generation += 1
                    return self.status(client)
                action = "bands_preview"
            if action == "timed_detach" and not self.timed:
                return self.status(client)
            if self.timed and action == "timed_detach":
                if self.owner == client:
                    self._detach_timed()
                return self.status(client)
            if action == "stop":
                reasons = {
                    "user": "Stopped sending targets. Servos may finish their last move and hold.",
                    "hidden": "Camera tab became hidden. Movement disarmed; keep the tab visible.",
                    "closed": "Camera page closed or reloaded. Movement disarmed.",
                }
                if not isinstance(stop_reason, str) or stop_reason not in reasons:
                    raise ValueError("Unknown stop reason")
                if stop_reason in ("hidden", "closed") and self.owner != client:
                    return self.status(client)
                if self.timed and stop_reason in ("hidden", "closed"):
                    if self.owner == client:
                        self._detach_timed()
                    return self.status(client)
                self._stop(reasons[stop_reason])
            elif action == "heartbeat":
                # Do not let a late heartbeat revive an already-expired lease.
                self.watchdog()
                if client == self.owner:
                    self.heartbeat_at = now
            elif action == "speed":
                wave_preview = self.mode == "bands" and self.owner == client and not self.muse_physical
                if not wave_preview and (self.mode != "preview" or self.owner is not None):
                    raise ValueError("Stop movement before changing speed.")
                if type(revision) is not int or revision != self.generation:
                    raise ValueError("Session changed. Wait for status before changing speed.")
                if type(speed) not in (int, float) or not math.isfinite(speed) or not 0.25 <= speed <= 2.0:
                    raise ValueError("Movement speed must be a finite number from 0.25 to 2.0.")
                self.speed = float(speed)
                if wave_preview:
                    self.muse.wave_speed = self.speed
                self.generation += 1
                self.message = f"Movement speed set to {self.speed:g}x. No movement started."
            elif action == "gestures_calibrate":
                self.watchdog()
                if (self.mode != "gestures" or self.owner != client or self.muse_physical
                        or type(revision) is not int or revision != self.generation):
                    raise ValueError("Start a motor-free gesture preview in this tab first.")
                if self.muse.connection_status != "connected":
                    raise ValueError("Wait for a clean resting signal before starting the prompts.")
                self.muse.gesture.start_calibration()
                self.heartbeat_at = now
                self.generation += 1
            elif action in ("muse_preview", "muse_ble_preview", "muse_arm", "bands_preview", "bands_arm",
                            "gestures_preview", "gestures_arm"):
                self.watchdog()
                band_mode = action.startswith("bands_")
                gesture_mode = action.startswith("gestures_")
                mode = "gestures" if gesture_mode else "bands" if band_mode else "muse"
                if type(revision) is not int or revision != self.generation:
                    raise ValueError("Session changed. Refresh the live Muse status.")
                if action.endswith("_preview"):
                    if self.mode != "preview" or self.owner is not None:
                        raise ValueError("Stop the current mode before starting Muse preview.")
                    try:
                        if gesture_mode:
                            self.muse = self.muse_factory(bluetooth=True, gestures=True)
                        elif band_mode:
                            self.muse = self.muse_factory(bluetooth=True, continuous=True)
                            self.muse.wave_speed = self.speed
                        elif action == "muse_ble_preview":
                            self.muse = self.muse_factory(bluetooth=True)
                        else:
                            self.muse = self.muse_factory()
                    except OSError as error:
                        raise ValueError(f"Cannot start Muse capture: {error}") from error
                    self.mode, self.owner = mode, client
                    self.timed = new_recording
                    if gesture_mode:
                        self.gesture_hold = False
                        self.gesture_writes = 0
                        self.gesture_pose = self.gesture_sent = None
                    self.muse_interruptions = self.muse.interruptions
                    self.muse_connection = {
                        "status": getattr(self.muse, "connection_status", "waiting"),
                        "detail": getattr(self.muse, "connection_detail", "Waiting for the Muse to connect and send samples..."),
                    }
                    self.park_on_close = False
                    self.muse_finger = "all" if band_mode or gesture_mode else 1
                    self.curls, self.muse_physical, self.muse_bent = None, False, False
                    self.frame_at = now
                    self.message = "Connecting to the Muse. Keep still until the quiet baseline is ready."
                else:
                    if self.timed:
                        if self.timed.start is None or not self.timed.board_ok():
                            raise ValueError("Wait for fresh Muse data and hand-controller telemetry.")
                    can_claim = self.timed and self.owner is None
                    if self.mode != mode or (self.owner != client and not can_claim) or self.muse_physical or not confirmed:
                        raise ValueError("Preview live Muse in this tab and confirm finger clearance first.")
                    if band_mode and self.muse.bands.drive is None:
                        raise ValueError("Wait for the six-second band baseline before arming.")
                    if gesture_mode and (self.muse.connection_status != "connected" or not self.muse.gesture.ready):
                        raise ValueError("Wait for a clean resting baseline before enabling gestures.")
                    if mode == "muse" and (self.muse.detector.threshold is None or self.muse.detector.quiet < 5):
                        raise ValueError("Wait for a quiet, calibrated signal before arming.")
                    bounds = load_limits()
                    if band_mode or gesture_mode:
                        finger = "all"
                    if finger != "all" and (type(finger) is not int or not 0 <= finger < 5 or bounds[finger] is None):
                        raise ValueError("Choose an enabled finger or all enabled fingers.")
                    if self.output:
                        self.output.begin()
                    self.muse_limits, self.muse_finger = bounds, finger
                    self.owner = client
                    self.muse.detector.reset_trigger()
                    if gesture_mode:
                        self.muse.gesture.reset_events()
                    self.muse_bent, self.curls = False, None
                    self.muse_physical = True
                    self.turn_control = band_mode and turn_control is True
                    self.pulse_control = band_mode and pulse_control is True
                    self.wave_wrist, self.wrist_due = None, 0.
                    self.message = ("Gesture control active. Waiting for a new gesture." if gesture_mode else
                                    "Continuous control active. Each band drives its assigned finger." if band_mode
                                    else "Live Muse armed. A new short pulse toggles the selected fingers.")
                self.heartbeat_at = now
                self.generation += 1
            elif action in ("session_preview", "session_run"):
                self.watchdog()
                if type(revision) is not int or revision != self.generation:
                    raise ValueError("Session changed. Wait for status before starting recorded playback.")
                if self.owner not in (None, client) or self.mode != "preview":
                    raise ValueError("Stop the current mode before starting recorded playback.")
                if action == "session_run" and not confirmed:
                    raise ValueError("Confirm that the robot fingers are clear before recorded movement.")
                limits = load_limits() if action == "session_run" else None
                self.session_limits = limits
                self.session_physical = action == "session_run"
                # Recorded playback must never trigger the legacy full-close on exit.
                self.park_on_close = False
                if self.session_physical and self.output:
                    self.output.begin()
                self.session_elapsed = 0.0
                self.session_quality_ok = False
                self.session_reason = "Waiting for five seconds of clean history"
                self.session_started = now
                self.frame_at = self.heartbeat_at = now
                self.mode, self.owner = "session", client
                self.generation += 1
                self.message = "Recorded EEG demonstration: " + ("bounded hand playback." if self.session_physical else "simulation only; no movement.")
            elif action in ("demo_preview", "demo_run"):
                self.watchdog()
                if self.owner not in (None, client) or self.mode != "preview":
                    raise ValueError("Stop the current mode before starting the EEG demo.")
                if action == "demo_run" and not confirmed:
                    raise ValueError("Confirm that the robot fingers are clear before demo movement.")
                self.demo_physical = action == "demo_run"
                if self.demo_physical and self.output:
                    self.output.begin()
                self.demo_elapsed = 0.0
                self.demo_started = now
                self.frame_at = self.heartbeat_at = now
                self.mode, self.owner = "demo", client
                self.generation += 1
                self.message = "Synthetic EEG demo: " + ("hand playback." if self.demo_physical else "charts only; no movement.")
            elif action in ("manual", "finger"):
                self.watchdog()
                if self.owner not in (None, client):
                    raise ValueError("Another browser tab controls this session. Stop it first.")
                if not confirmed:
                    raise ValueError("Confirm that the robot fingers are clear before manual movement.")
                if action == "manual":
                    if self.mode != "preview":
                        raise ValueError("Stop movement before starting manual control.")
                    if self.output:
                        self.output.begin()
                    self.manual_curls = [None] * 5
                    self.curls, self.detected, self.stable = None, False, 0
                    self.mode, self.owner = "manual", client
                    self.frame_at = now
                    self.message = "Manual control enabled. Choose a finger; no targets sent yet."
                else:
                    if self.mode != "manual" or self.owner != client:
                        raise ValueError("Enable manual control in this tab first.")
                    if type(revision) is not int or revision != self.generation:
                        raise ValueError("Manual session changed. Wait for status and try again.")
                    if finger != "all" and (type(finger) is not int or not 0 <= finger < len(FINGERS)):
                        raise ValueError('Finger must be an integer from 0 to 4, or "all".')
                    if type(curl) not in (int, float) or not math.isfinite(curl) or not 0 <= curl <= 1:
                        raise ValueError("Finger curl must be a finite number from 0 to 1.")
                    if finger == "all":
                        self.manual_curls = [curl] * len(FINGERS)
                        name = "All fingers"
                    else:
                        self.manual_curls[finger] = curl
                        name = FINGERS[finger]
                    self.message = f"Manual target: {name} {curl:.0%} curled. Wrist unchanged."
                self.heartbeat_at = now
                self.generation += 1
            elif action in ("track", "copy"):
                if self.owner not in (None, client):
                    raise ValueError("Another browser tab controls this session. Stop it first.")
                if self.mode in ("manual", "demo", "session", *MUSE_MODES):
                    raise ValueError("Stop manual movement before starting tracking.")
                if orientation not in ORIENTATIONS:
                    raise ValueError("Unknown camera orientation")
                if action == "copy":
                    if not confirmed:
                        raise ValueError("Confirm that the robot fingers are clear before copying.")
                    if (self.mode != "track" or not self.detected or self.stable < 3
                            or now - self.seen_at > 0.6 or orientation != self.orientation):
                        raise ValueError("Preview tracking first; keep one hand clearly visible.")
                    if self.output:
                        self.output.begin()
                else:
                    self.curls, self.detected, self.stable = None, False, 0
                self.mode, self.owner, self.orientation = action, client, orientation
                self.heartbeat_at = now
                self.frame_at = now
                self.generation += 1
                self.message = "Copying armed." if action == "copy" else "Loading hand tracker..."
            else:
                raise ValueError("Unknown feature action")
            return self.status(client)

    def watchdog(self):
        with self.lock:
            now = self.clock()
            if self.timed:
                try:
                    self._poll_timed(now)
                except (OSError, ValueError, RuntimeError) as exc:
                    self._stop(f"Timed recording stopped. {exc}")
                return
            if self.mode != "preview" and now - self.heartbeat_at > BROWSER_TIMEOUT:
                self._stop(f"Browser disconnected or inactive: no heartbeat for {BROWSER_TIMEOUT:g}s. "
                           "Enable a mode again to resume.")
            elif self.mode == "demo" and now - self.demo_started >= DEMO_DURATION:
                self.demo_elapsed = DEMO_DURATION
                self._stop("10-second EEG demo complete. No more targets; fingers may finish moving and hold.")
            elif self.mode == "session" and now - self.session_started >= SESSION_DURATION:
                self.session_elapsed = SESSION_DURATION
                self._stop("Recorded playback complete. No more targets; fingers may finish moving and hold.")
            elif self.mode in ("copy", "manual", "demo", "session", *MUSE_MODES):
                if now - self.frame_at > 0.8 and self.mode not in MUSE_MODES:
                    self._stop("Camera stalled. Movement disarmed.")
                elif self.mode == "copy" and now - self.seen_at > 0.6:
                    self._stop("Hand tracking lost. Copying disarmed; start tracking to resume.")
                elif self.mode in MUSE_MODES:
                    fault = self.muse.fault()
                    if fault:
                        self._stop(f"Live Muse stopped: {fault}")
                    else:
                        self._check_muse_signal()

    def _check_muse_signal(self):
        if self.muse_interruptions != self.muse.interruptions:
            self.wrist_step = None
            self.muse_interruptions = self.muse.interruptions
            if self.muse_physical:
                if self.mode == "gestures":
                    self.gesture_hold = True
                    self.curls = None
                    self.muse.gesture.reset_events()
                    self.message = self.muse.connection_detail
                    return
                if self.timed:
                    self.timed.hold()
                    self.curls = None
                    return
                self.muse_physical = self.muse_bent = False
                self.curls = None
                self.generation += 1
                self.last_stop = f"Finger movement paused. {self.muse.last_issue} Arm again after calibration."
            self.message = self.muse.connection_detail

    def _detach_timed(self):
        self.owner = None
        self.muse_physical = False
        self.timed.hold_since = self.curls = None
        self.generation += 1
        self.message = "Finger movement off. The timed session continues on the Pi."

    def _poll_timed(self, now):
        rec = self.timed
        if rec.start is not None and now >= rec.start + rec.duration:
            self._stop("Timed Muse session complete.")
            return
        if rec.start is None and now - rec.created >= 90:
            self._stop(f"Connection check expired. {rec.board_detail} {self.muse.connection_detail}")
            return
        if self.owner is not None and now - self.heartbeat_at > BROWSER_TIMEOUT:
            self._detach_timed()
        if now >= rec.board_retry:
            try:
                if self.output is None:
                    self.output = self.output_factory()
                if not rec.monitoring:
                    self.output.board.enable_reception(True)
                    self.output.board.get_battery()  # Discard telemetry queued before this check.
                    rec.monitoring = True
                voltage = self.output.board.get_battery()
                if voltage is not None:
                    rec.board_last = now
                rec.board_detail = ("Hand controller verified." if rec.board_ok()
                                    else "Waiting for fresh hand-controller telemetry.")
                rec.board_retry = now + .15
            except (OSError, RuntimeError, ValueError, ImportError) as exc:
                self._timed_board_lost(exc)
        self.muse.read()
        self._check_muse_signal()
        clean = self.muse.connection_status in USABLE_BANDS and rec.board_ok()
        if rec.start is None and self.muse.connection_status == "connected" and rec.board_ok():
            rec.begin(self.muse)
        if self.muse_physical:
            if not clean:
                rec.hold()
                self.curls = None
            elif rec.hold_since is not None:
                self.output.begin()
                rec.hold_since = None
                rec.resumes += 1
        self.message = "Timed Muse session recording." if rec.start is not None and clean else self.muse.connection_detail
        if not rec.board_ok():
            self.message = rec.board_detail

    def _timed_board_lost(self, exc):
        rec = self.timed
        rec.board_detail = f"Hand controller unavailable. {exc}"
        rec.board_last = None
        rec.board_retry = self.clock() + 2
        rec.monitoring = False
        if self.output:
            try:
                self.output.close()
            except OSError:
                pass
            self.output = None
        self.curls = None
        if self.muse_physical:
            rec.hold()

    def _move_targets(self, curls, mode):
        if self.output is None:
            self.output = self.output_factory()
        self.output.speed = min(1.0, self.speed) if mode in ("session", "muse", "gestures") else self.speed
        motion = getattr(self.muse, "motion", None) if mode == "bands" else None
        if self.pulse_control and isinstance(motion, MotionSensors):
            bpm = motion.pulse(self.clock())
            if bpm is not None:
                self.output.speed *= max(.65, min(1., .65 + (bpm-60)*.35/45))
        # Opening a UART may take time: re-check the watchdog before writing.
        self.watchdog()
        if (self.mode == mode and (mode not in MUSE_MODES or self.muse_physical)
                and (mode != "gestures" or not self.gesture_hold)
                and (not self.timed or (self.timed.hold_since is None and self.timed.board_ok()
                                       and self.muse.connection_status in USABLE_BANDS
                                       and curls is self.curls))):
            try:
                previous = self.pulses
                self.pulses = self.output.move(curls, self.clock())
                if self.turn_control and isinstance(motion, MotionSensors) and self.clock() >= self.wrist_due:
                    turn = motion.turn(self.clock())
                    if turn is not None and turn != self.wave_wrist and (turn or self.wave_wrist is not None):
                        offset, seconds = WRIST_SWEEP[{1:0, -1:1, 0:2}[turn]]
                        self.output.move_wrist(offset, seconds)
                        self.wave_wrist, self.wrist_due = turn, self.clock()+seconds
                if self.timed and self.pulses is not None and self.pulses != previous:
                    self.timed.target_changes += 1
            except (RuntimeError, OSError) as exc:
                if not self.timed:
                    raise
                self._timed_board_lost(exc)

    def _gesture_motion(self, event):
        if event in GESTURE_POSES:
            self.gesture_pose = event
            self.curls = map_targets(GESTURE_POSES[event], self.muse_limits)
        elif event == "double" and self.wrist_step is None:
            self.wrist_step, self.wrist_due = 0, self.clock()
        if self.curls is not None:
            targets = self.curls
            previous = self.output.writes if self.output else 0
            self._move_targets(targets, "gestures")
            if self.output and self.output.writes != previous:
                self.gesture_writes += 1
                self.gesture_sent = self.gesture_pose
            if self.output and self.output.reached_targets(targets):
                self.curls = None
        if self.wrist_step is None or self.clock() < self.wrist_due:
            return
        if self.output is None:
            self.output = self.output_factory()
        self.watchdog()
        if self.mode != "gestures" or not self.muse_physical or self.wrist_step is None:
            return
        offset, seconds = WRIST_SWEEP[self.wrist_step]
        self.output.move_wrist(offset, seconds)
        self.gesture_writes += 1
        self.gesture_sent = "double"
        self.wrist_due = self.clock()+seconds
        self.wrist_step = self.wrist_step+1 if self.wrist_step+1 < len(WRIST_SWEEP) else None

    def process(self, frame):
        with self.lock:
            self.watchdog()
            if self.mode == "preview":
                return frame
            generation, orientation = self.generation, self.orientation
        try:
            with self.lock:
                if generation != self.generation:
                    return frame
                if self.mode in MUSE_MODES:
                    self.frame_at = self.clock()
                    detector = self.muse.detector
                    before = detector.events
                    gesture = self.muse.gesture if self.mode == "gestures" else None
                    previous_gesture = gesture.count if gesture else None
                    if not self.timed:
                        self.muse.read()
                    self._check_muse_signal()
                    detector = self.muse.detector
                    self.muse_connection = {
                        "status": getattr(self.muse, "connection_status", "waiting"),
                        "detail": getattr(self.muse, "connection_detail", "Waiting for Muse samples..."),
                    }
                    if self.muse.connection_status in ("waiting", "reconnecting", "calibrating", "poor_contact"):
                        self.message = self.muse.connection_detail
                        return frame
                    if self.mode == "gestures":
                        if self.muse_physical:
                            if self.gesture_hold:
                                if self.muse.gesture.ready and self.muse.connection_status == "connected":
                                    self.gesture_hold = False
                                    if self.output:
                                        self.output.begin()
                                return frame
                            event = gesture.last if gesture is self.muse.gesture and gesture.count != previous_gesture else None
                            self._gesture_motion(event)
                        self.message = self.muse.connection_detail
                        return frame
                    if self.mode == "bands":
                        if self.timed and (self.timed.start is None or not self.timed.board_ok()
                                           or self.timed.hold_since is not None):
                            return frame
                        drive = self.muse.bands.drive
                        if drive is not None:
                            if self.muse_physical:
                                self.curls = map_targets(drive, self.muse_limits)
                                self._move_targets(self.curls, "bands")
                            else:
                                self.message = "Live band preview. Try a gentle jaw clench and watch the five meters."
                        return frame
                    if detector.threshold is not None and not self.muse_physical:
                        self.message = "Preview only. Blink once and watch the pulse counter."
                    if self.muse_physical and detector.events != before:
                        self.muse_bent = not self.muse_bent
                        targets = map_targets([.5 if self.muse_bent else .25] * 5, self.muse_limits)
                        self.curls = [v if self.muse_finger in ("all", i) else None
                                      for i, v in enumerate(targets)]
                    if self.muse_physical and self.curls is not None:
                        self._move_targets(self.curls, "muse")
                    return frame
                if self.mode == "session":
                    self.frame_at = self.clock()
                    self.session_elapsed = min(SESSION_DURATION, self.frame_at - self.session_started)
                    row = sample_at(self.session_elapsed)
                    self.curls = list(row["finger_curls"])
                    self.session_quality_ok = row["quality_ok"]
                    self.session_reason = row["reason"]
                    if self.session_physical and self.session_quality_ok:
                        self.curls = map_targets(row["normalized"], self.session_limits)
                        self._move_targets(self.curls, "session")
                    return frame
                if self.mode == "demo":
                    self.frame_at = self.clock()
                    self.demo_elapsed = min(DEMO_DURATION, self.frame_at - self.demo_started)
                    self.curls = targets_at(self.demo_elapsed)
                    if self.demo_physical:
                        self._move_targets(self.curls, "demo")
                    return frame
                if self.mode == "manual":
                    self.frame_at = self.clock()
                    if any(value is not None for value in self.manual_curls):
                        self._move_targets(self.manual_curls, "manual")
                    return frame
            if self.tracker is None:
                self.tracker = self.tracker_factory()
            started = self.clock()
            image, curls, count = self.tracker.process(frame, orientation)
            with self.lock:
                self.watchdog()
                if generation != self.generation:
                    return frame
                self.frame_at = self.clock()
                if self.frame_at - started > 0.6:
                    self._stop("Tracking is too slow for copying. Reduce the camera resolution.")
                    return image
                self.detected = curls is not None
                if curls is None:
                    self.stable = 0
                    self.curls = None
                    self.message = "Show exactly one hand." if count > 1 else "No clear hand detected."
                    return image
                self.seen_at = self.frame_at
                self.stable += 1
                if self.curls is None:
                    self.curls = curls
                else:
                    self.curls = [0.65 * old + 0.35 * new for old, new in zip(self.curls, curls)]
                self.message = "Tracking fingers (no movement)."
                if self.mode == "copy" and self.stable >= 3:
                    self._move_targets(self.curls, "copy")
                    if self.mode == "copy":
                        self.message = "Copying finger curls. Wrist is not controlled."
                return image
        except Exception as error:
            with self.lock:
                self._stop(f"Feature stopped: {error}")
            return frame

    def close(self):
        self.stop("Application shutting down; no further targets will be sent.")
        try:
            if self.tracker:
                self.tracker.close()
        finally:
            if self.output:
                try:
                    # Only reached if movement was confirmed earlier in this run.
                    if self.park_on_close:
                        print("[hand control] Closing all fingers before exit...", flush=True)
                        self.output.park([1.0] * len(FINGERS))
                except Exception as error:
                    print(f"[hand control] Could not close fingers on exit: {error}", flush=True)
                finally:
                    self.output.close()
