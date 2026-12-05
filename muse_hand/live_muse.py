"""Read live Muse data on the Pi and detect brief signal pulses."""

import os
from collections import deque
from pathlib import Path
import statistics
import subprocess
import sys
import time
from muse_bluetooth import AUX_FRAME, AUX_TAG, DEVICE_NAME, GAP_ROW
from muse_sensors import MotionSensors


# arecord interprets small numeric rates as kHz. Use explicit 8 kHz PCM.
RATE = 8000
BLOCK = RATE // 16
BLOCK_BYTES = BLOCK * 4 * 2
STALE = 0.55
ELECTRODES = ("TP9", "AF7", "AF8", "TP10")
USABLE_BANDS = ("connected", "partial")


def receiver_device(root=Path("/proc/asound")):
    matches = []
    for card in root.glob("card[0-9]*"):
        stream = card / "stream0"
        if not stream.is_file():
            continue
        desc = stream.read_text(errors="replace")
        if "museycal" in desc.lower() and "Capture:" in desc and "Channels: 4" in desc.split("Capture:", 1)[1]:
            matches.append("plughw:" + card.name[4:] + ",0")
    if len(matches) != 1:
        raise ValueError(f"Found {len(matches)} MuseYcal four-channel capture devices on the Pi. "
                         "Power on the Muse and check the ESP32 USB data connection, then retry.")
    return matches[0]


class PoorContact(ValueError):
    pass


class PulseDetector:
    def __init__(self, clip_limit=32760):
        self.clip_limit = clip_limit
        self.center = None
        self.baseline = []
        self.threshold = None
        self.level = 0.0
        self.channels = [0.0] * 4
        self.trace = deque(maxlen=256)
        self.events = 0
        self.flat = [0] * 4
        self.blocks = 0
        self.reset_trigger()

    def reset_trigger(self):
        self.active = 0
        self.quiet = 0
        self.eligible = False

    def feed(self, block):
        import numpy as np

        values = block.astype(float)
        # Eight equal-duration bins per 1/16-second block give a 128 Hz display.
        for section in np.array_split(values, 8):
            self.trace.append(section.mean(axis=0).round().astype(int).tolist())
        self.blocks += 1
        self.flat = np.where(np.ptp(values, axis=0) < 2, np.asarray(self.flat) + 1, 0)
        clipped = np.abs(values) >= self.clip_limit
        bad = self.flat >= 5
        if clipped.mean() > .05:
            bad |= clipped.any(axis=0)
        if bad.any():
            labels = ("TP9", "AF7", "AF8", "TP10") if self.clip_limit == 2047 else ("Ch 1", "Ch 2", "Ch 3", "Ch 4")
            names = ", ".join(name for name, flag in zip(labels, bad) if flag)
            raise PoorContact(f"Receiving samples. Check {names} for flat or clipped signal.")
        mean = values.mean(axis=0)
        if self.center is None:
            self.center = mean
        power = ((values - self.center) ** 2).mean(axis=0)
        self.center += .18 * (mean - self.center)
        self.level = float(np.sqrt(power.mean()))
        self.channels = np.sqrt(power).round(1).tolist()
        if self.threshold is None:
            if self.blocks > 8:
                self.baseline.append(self.level)
            if len(self.baseline) == 48:
                median = statistics.median(self.baseline)
                mad = statistics.median(abs(x - median) for x in self.baseline)
                self.threshold = max(8., 2.8 * median, median + 6 * mad)
            return
        if self.level >= self.threshold:
            if self.active == 0:
                self.eligible = self.quiet >= 5
            self.active += 1
            self.quiet = 0
        elif self.level < .7 * self.threshold:
            if self.eligible and 1 <= self.active <= 9:
                self.events += 1
            self.active = 0
            self.eligible = False
            self.quiet += 1
        elif self.active:
            self.active += 1


class BandPower:
    """Five independent band powers from the native 256 Hz four-channel stream."""

    ranges = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))

    @staticmethod
    def engagement_index(power):
        _, theta, alpha, beta, _ = power
        slow = theta + alpha
        return float(beta / slow) if slow > power.sum() * 1e-12 else None

    def __init__(self):
        import numpy as np

        self.blocks = deque(maxlen=32)  # Two seconds in 1/16-second blocks.
        self.ticks = 0
        self.window = np.hanning(512)
        frequencies = np.fft.rfftfreq(512, d=1 / 256)
        self.bins = [(frequencies >= low) & (frequencies < high) for low, high in self.ranges]
        self.baseline = []
        self.reference = None
        self.change_db = None
        self.slow_fast_ratio = None
        self.engagement = None
        self.drive = None
        self.previous = np.full(5, .35)
        self.clean_blocks = np.zeros(4, dtype=int)
        self.channels = ()

    def feed(self, block, speed=1.):
        import numpy as np

        self.blocks.append(block)
        self.ticks += 1
        # A channel must be clean throughout the current FFT window. One
        # noisy contact cannot contribute power to the remaining electrodes.
        values = block.astype(float)
        clean = (np.ptp(values, axis=0) >= 2) & ((np.abs(values) >= 2047).mean(axis=0) <= .05)
        self.clean_blocks = np.where(clean, np.minimum(32, self.clean_blocks + 1), 0)
        channels = tuple(np.flatnonzero(self.clean_blocks >= 32).tolist())
        changed = channels != self.channels
        self.channels = channels
        if len(channels) < (4 if self.reference is None else 2):
            self.drive = self.change_db = self.slow_fast_ratio = self.engagement = None
            if self.reference is None:
                self.baseline.clear()
            return
        if self.ticks % 4 and not changed:
            return
        samples = np.concatenate(self.blocks)
        centered = samples - samples.mean(axis=0)
        fft = np.fft.rfft(centered * self.window[:, None], axis=0)
        spectrum = np.abs(fft) ** 2 * (2 / (512 * np.sum(self.window**2)))
        powers = np.array([spectrum[bins].sum(axis=0) for bins in self.bins])
        if self.reference is None:
            self.baseline.append(powers)
            if len(self.baseline) < 17:
                return
            self.reference = np.median(self.baseline, axis=0)
        # Compare each band to its own resting power. An increase in one band
        # does not force the other four to decrease.
        power = powers[:, channels].mean(axis=1)
        self.engagement = self.engagement_index(power)
        _, theta, alpha, beta, gamma = power
        fast = beta + gamma
        # At numerical zero a ratio is undefined. Use linear power before
        # the separate baseline and log conversion used to drive the hand.
        self.slow_fast_ratio = (float((theta + alpha) / fast)
                                if fast > np.finfo(float).eps * max(1., power.sum()) else None)
        db = 10 * np.log10((power + 1.) /
                           (self.reference[:, channels].mean(axis=1) + 1.))
        desired = np.clip(.35 + db / 22., 0., 1.)
        max_change = .08 * speed
        self.previous += np.clip(desired - self.previous, -max_change, max_change)
        self.drive = self.previous.tolist()
        self.change_db = db.round(1).tolist()


class MuseInput:
    def __init__(self, bluetooth=False, continuous=False, gestures=False):
        if continuous and not bluetooth:
            raise ValueError("Continuous band control requires the Pi Bluetooth input.")
        self.bluetooth = bluetooth
        self.continuous = continuous
        self.wave_speed = 1.
        self.gesture_mode = gestures
        self.motion = MotionSensors() if continuous else None
        if bluetooth:
            self.device = f"{DEVICE_NAME} (Pi Bluetooth)"
            self.rate = 256
            self.start_timeout = 29
            command = [sys.executable, "-B", str(Path(__file__).with_name("muse_bluetooth.py")), "--mark-gaps"]
            if continuous:
                command.append("--sensors")
        else:
            self.device = receiver_device()
            self.rate = RATE
            self.start_timeout = 3
            command = ["arecord", "-q", "--fatal-errors", "-D", self.device, "-t", "raw",
                       "-f", "S16_LE", "-c", "4", "-r", str(RATE), "--buffer-time=160000",
                       "--period-time=20000"]
        self.block_bytes = self.rate // 16 * 8
        self.command = command
        self.process = None
        self.retry_at = None
        self.retry_delay = 2
        self.samples = self.gaps = self.retries = self.interruptions = 0
        self.on_block = None
        self.last_issue = ""
        self.pending = bytearray()
        self.signal_input = bytearray()
        self._reset_signal()
        self._start()

    def _reset_signal(self):
        old_gesture = getattr(self, "gesture", None)
        self.detector = PulseDetector(2047 if self.bluetooth else 32760)
        self.bands = BandPower() if self.continuous else None
        self.gesture = None
        if getattr(self, "gesture_mode", False):
            from muse_gestures import GestureDetector
            self.gesture = GestureDetector(personal=True)
            if old_gesture and old_gesture.calibration and old_gesture.calibration.status()["active"]:
                old_gesture.calibration.result = {"summary":"The Bluetooth stream was interrupted. Restart calibration when samples resume."}
                self.gesture.calibration = old_gesture.calibration

    def _start(self):
        self.started = time.monotonic()
        self.last = None
        self.connection_status = "waiting"
        self.connection_detail = "Waiting for the Muse to connect and send samples..."
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            os.set_blocking(self.process.stdout.fileno(), False)
        except Exception:
            self.close()
            raise

    def _lost(self, detail):
        self.last_issue = self.connection_detail = detail
        self.connection_status = "disconnected"
        if not self.bluetooth:
            return detail
        self._close_process()
        self.pending.clear()
        self.signal_input.clear()
        if self.motion is not None:
            self.motion.reset()
        self._reset_signal()
        self.interruptions += 1
        self.retry_at = time.monotonic() + self.retry_delay
        self.connection_status = "reconnecting"
        self.connection_detail = f"{detail} Retrying Bluetooth in {self.retry_delay}s."
        self.retry_delay = min(16, 2 * self.retry_delay)

    def fault(self):
        if self.retry_at is not None:
            if time.monotonic() >= self.retry_at:
                self.retry_at = None
                self.retries += 1
                try:
                    self._start()
                except OSError as exc:
                    return self._lost(str(exc))
            return None
        if self.process.poll() is not None:
            detail = self.process.stderr.read(512).decode(errors="replace").strip()
            return self._lost(detail or "Muse capture ended.")
        now = time.monotonic()
        if self.last is None:
            if now - self.started > self.start_timeout:
                return self._lost("Muse did not respond. Check headband power and the selected input.")
            return None
        if now - self.last > STALE:
            return self._lost("No fresh Muse samples within the movement timeout.")
        return None

    def read(self):
        error = self.fault()
        if error:
            raise ValueError(error)
        if self.process is None:
            return
        try:
            raw = os.read(self.process.stdout.fileno(), 65536)
        except BlockingIOError:
            return
        if not raw:
            error = self._lost("Muse capture disconnected.")
            if error:
                raise ValueError(error)
            return
        self.pending.extend(raw)
        if self.motion is not None:
            data = bytearray()
            offset = 0
            while offset + 8 <= len(self.pending):
                if self.pending.startswith(AUX_TAG, offset):
                    if offset + AUX_FRAME.size > len(self.pending):
                        break
                    _, number, stamp, packet = AUX_FRAME.unpack_from(self.pending, offset)
                    self.motion.feed(number, stamp, packet)
                    offset += AUX_FRAME.size
                else:
                    data.extend(self.pending[offset:offset+8])
                    offset += 8
            del self.pending[:offset]
        else:
            end = len(self.pending) // 8 * 8
            data = bytes(self.pending[:end])
            del self.pending[:end]
        if len(data) > self.rate * 8 * STALE:
            error = self._lost("Muse samples arrived too late for movement.")
            if error:
                raise ValueError(error)
            return
        # Pipe reads can split rows. Only aligned rows from the BLE worker
        # can be gap markers. Never join a pulse or FFT window across a gap.
        start = 0
        if self.bluetooth:
            for pos in range(0, len(data), 8):
                if data[pos:pos+8] == GAP_ROW:
                    self._feed_rows(data[start:pos])
                    self.gaps += 1
                    self.interruptions += 1
                    self.last_issue = "Missing EEG packet group. Measuring a fresh baseline."
                    self.signal_input.clear()
                    self._reset_signal()
                    self.connection_status = "calibrating"
                    self.connection_detail = self.last_issue
                    start = pos + 8
        self._feed_rows(data[start:])

    def _feed_rows(self, data):
        import numpy as np

        if data:
            self.samples += len(data) // 8
            self.last = time.monotonic()
        self.signal_input.extend(data)
        while len(self.signal_input) >= self.block_bytes:
            chunk = bytes(self.signal_input[:self.block_bytes])
            del self.signal_input[:self.block_bytes]
            block = np.frombuffer(chunk, dtype="<i2").reshape(-1, 4)
            self._measure(block)
            if self.on_block is not None:
                self.on_block(block, self)

    def _measure(self, block):
        if self.gesture is not None:
            try:
                self.detector.feed(block)
            except PoorContact:
                self.detector.reset_trigger()
            self.gesture.feed(block)
            if not self.gesture.contact:
                if self.connection_status != "poor_contact":
                    self.interruptions += 1
                self.connection_status = "poor_contact"
                self.last_issue = self.connection_detail = "Check forehead and ear contact. Waiting for clean gesture signals."
            elif self.gesture.thresholds is None:
                self.connection_status = "calibrating"
                self.connection_detail = "Measuring resting signal. Relax your eyes and jaw."
            else:
                self.retry_delay = 2
                self.connection_status = "connected"
                self.connection_detail = "Connected and receiving live samples."
            return
        calibrated_bands = self.bands is not None and self.bands.reference is not None
        try:
            self.detector.feed(block)
        except PoorContact as exc:
            self.detector.reset_trigger()
            if not calibrated_bands:
                if self.connection_status != "poor_contact":
                    self.interruptions += 1
                    flat = self.detector.flat
                    self._reset_signal()
                    self.detector.flat = flat
                self.last_issue = self.connection_detail = str(exc)
                self.connection_status = "poor_contact"
                return
        if self.bands is not None:
            self.bands.feed(block, self.wave_speed)
            if calibrated_bands and len(self.bands.channels) < 4:
                excluded = ", ".join(name for i, name in enumerate(ELECTRODES) if i not in self.bands.channels)
                if self.bands.drive is not None:
                    self.connection_status = "partial"
                    self.connection_detail = f"Tracking with {len(self.bands.channels)} electrodes. Excluding {excluded}."
                else:
                    if self.connection_status != "poor_contact":
                        self.interruptions += 1
                    self.connection_status = "poor_contact"
                    self.last_issue = self.connection_detail = f"Holding until two electrodes recover. Check {excluded}."
                return
        if self.detector.threshold is None or (self.bands is not None and self.bands.drive is None):
            self.connection_status = "calibrating"
            self.connection_detail = "Receiving samples. Keep still for a fresh resting baseline."
            return
        self.retry_delay = 2
        self.connection_status = "connected"
        self.connection_detail = "Connected and receiving live samples."

    def _close_process(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=.4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        self.process.stderr.close()
        self.process = None

    def close(self):
        self.retry_at = None
        self._close_process()
        self.connection_status = "disconnected"
        self.connection_detail = "Muse preview stopped."
