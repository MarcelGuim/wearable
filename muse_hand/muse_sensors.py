"""Motion and optical samples from the classic Muse Bluetooth protocol."""

from collections import Counter, defaultdict, deque
import csv
import json
import math
import statistics
import struct

import numpy as np


NAMES = {9: "gyro", 10: "accel", 15: "ppg1", 16: "ppg2", 17: "ppg3"}


class MotionSensors:
    def __init__(self):
        self.rows = {name: deque(maxlen=800) for name in NAMES.values()}
        self.sequence = {}
        self.last_estimate = -math.inf
        self.bpm = None
        self.on_packet = None

    def reset(self):
        for rows in self.rows.values():
            rows.clear()
        self.sequence.clear()
        self.last_estimate = -math.inf
        self.bpm = None

    def feed(self, number, stamp, packet):
        name = NAMES[number]
        seq = int.from_bytes(packet[:2], "big")
        rows = self.rows[name]
        if rows and (seq != (self.sequence[name]+1) % 65536 or stamp-rows[-1][0] > .5):
            rows.clear()
            if name in ("ppg2", "ppg3", "gyro"):
                self.bpm = None
        self.sequence[name] = seq
        if number < 15:
            rate = 52
            scale = .0074768 if number == 9 else .0000610352
            values = [tuple(round(v*scale, 5) for v in xyz)
                      for xyz in struct.iter_unpack(">hhh", packet[2:])]
        else:
            rate = 64
            values = [(int.from_bytes(packet[i:i+3], "big"),) for i in range(2,20,3)]
        times = [stamp-(len(values)-1-i)/rate for i in range(len(values))]
        rows.extend(zip(times, values))
        if number == 17 and stamp-self.last_estimate >= 1:
            self.last_estimate = stamp
            self.bpm = self._pulse(stamp)
        if self.on_packet:
            self.on_packet(name, seq, times, values, self.pulse(stamp))

    def _pulse(self, now):
        gyro = [math.hypot(*xyz) for t, xyz in self.rows["gyro"] if now-8 <= t <= now]
        if len(gyro) < 360 or np.percentile(gyro, 90) > 35:
            return None
        estimates = []
        for name in ("ppg2", "ppg3"):
            rows = list(self.rows[name])[-512:]
            if len(rows) != 512 or abs(rows[-1][0]-now) > .3 or abs(rows[-1][0]-rows[0][0]-8) > .5:
                return None
            data = np.array([v[0] for _, v in rows], dtype=float)
            data -= np.convolve(np.pad(data, 32, mode="edge"), np.ones(65)/65, mode="valid")
            freq = np.fft.rfftfreq(2048, 1/64)
            band = (freq >= .75) & (freq <= 3)
            power = abs(np.fft.rfft(data*np.hanning(len(data)), 2048)[band])**2
            peak = freq[band][power.argmax()]
            if power.sum() < 1 or power[abs(freq[band]-peak) <= .16].sum() < .55*power.sum():
                return None
            estimates.append(60*peak)
        if abs(estimates[0]-estimates[1]) <= 5:
            return round(statistics.mean(estimates))

    def pulse(self, now):
        return self.bpm if 0 <= now-self.last_estimate <= 1.6 else None

    def turn(self, now):
        rows = self.rows["gyro"]
        if not rows or now-rows[-1][0] > .3:
            return None
        recent = [v[2] for t,v in reversed(rows) if now-.25 <= t <= now]
        if len(recent) >= 7:
            rate = statistics.median(recent)
            return 1 if rate > 18 else -1 if rate < -18 else 0

    def snapshot(self, now):
        # One point per packet keeps the live payload small. Full resolution is saved.
        result = {}
        for name, rows in self.rows.items():
            stride = 6 if name.startswith("ppg") else 3
            result[name] = [[round(t-now, 3), *v] for t,v in list(rows)[::-stride]
                            if now-5 <= t <= now][::-1]
        return {"traces": result, "bpm": self.pulse(now)}


class SensorRecording:
    def __init__(self, directory, start, duration):
        self.directory, self.start, self.duration = directory, start, duration
        self.file = (directory/"sensors.csv").open("x", newline="", encoding="ascii")
        self.writer = csv.writer(self.file)
        self.writer.writerow(("session_s", "stream", "packet_counter", "sample_in_packet",
                              "x", "y", "z", "optical_counts"))
        self.counts = Counter()
        self.seconds = defaultdict(dict)

    def packet(self, name, seq, times, values, bpm):
        for i, (stamp, v) in enumerate(zip(times, values)):
            t = stamp-self.start
            if not 0 <= t < self.duration:
                continue
            self.writer.writerow((round(t, 5), name, seq, i, *(v if len(v)==3 else ("","","")), v[0] if len(v)==1 else ""))
            self.counts[name] += 1
            bucket = self.seconds[int(t)]
            if name in ("gyro", "accel"):
                peak = math.hypot(*v)
                if peak > bucket.get(name, -1):
                    bucket[name] = round(peak, 3)
                    if name == "gyro":
                        bucket["turn_at"] = round(t, 2)
            else:
                limits = bucket.setdefault(name, [v[0], v[0]])
                limits[0], limits[1] = min(limits[0],v[0]), max(limits[1],v[0])
                if name == "ppg3" and bpm is not None and t >= 8:
                    bucket["bpm"] = bpm

    def finish(self):
        self.file.close()
        timeline = [[t, v] for t,v in sorted(self.seconds.items())]
        (self.directory/"sensor-timeline.json").write_text(json.dumps(timeline), encoding="ascii")
        pulse = [v["bpm"] for _,v in timeline if "bpm" in v]
        turns = [v for _,v in timeline if "gyro" in v]
        peak = max(turns, key=lambda v:v["gyro"], default={})
        return {"samples": dict(self.counts), "pulse_seconds": len(pulse),
                "median_bpm": statistics.median(pulse) if pulse else None,
                "pulse_range": [min(pulse), max(pulse)] if pulse else None,
                "peak_rotation": peak.get("gyro"), "peak_at": peak.get("turn_at"),
                "peak_accel": max((v["accel"] for _,v in timeline if "accel" in v), default=None)}
