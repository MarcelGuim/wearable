"""Timed four-channel Muse recordings stored on the Raspberry Pi."""

import csv
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
from pathlib import Path
from uuid import uuid4
from muse_sensors import MotionSensors, SensorRecording


RECORDINGS = Path(__file__).with_name("muse_recordings")
RATE = 256


def report_history(root):
    reports = []
    for path in sorted(root.glob("*/report.json"), reverse=True):
        try:
            report = json.loads(path.read_text())
            if report.get("id") == path.parent.name:
                reports.append(report)
        except (OSError, ValueError):
            continue
    return reports


@lru_cache(maxsize=6)
def waveform_envelope(path, elapsed, modified_ns):
    """Reduce a completed recording to time-aligned min/max ranges per electrode."""
    bins = min(240, max(1, math.ceil(elapsed * 8)))
    data = [None] * bins
    with path.open(newline="", encoding="ascii") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        stamp = header.index("block_received_s")
        columns = [header.index(name) for name in ("TP9", "AF7", "AF8", "TP10")]
        for row in rows:
            index = min(bins - 1, max(0, int(float(row[stamp]) * bins / max(.001, elapsed))))
            bucket = data[index]
            values = [int(row[col]) for col in columns]
            if bucket is None:
                data[index] = [[v, v] for v in values]
            else:
                for limits, v in zip(bucket, values):
                    if v < limits[0]:
                        limits[0] = v
                    if v > limits[1]:
                        limits[1] = v
    return {"elapsed": elapsed, "ranges": data}


def latest_report(root):
    if root.is_dir():
        for path in sorted(root.glob("*/report.json"), reverse=True):
            try:
                return json.loads(path.read_text())
            except (OSError, ValueError):
                continue
    return None


def waveform_detail(path, start):
    """Read a two-second view of the original samples, including segment breaks."""
    points = []
    with path.open("rb") as stream:
        header = stream.readline().decode("ascii").strip().split(",")
        stamp, segment = [header.index(key) for key in ("block_received_s", "segment")]
        electrodes = [header.index(key) for key in ("TP9", "AF7", "AF8", "TP10")]
        first = low = stream.tell()
        high = stream.seek(0, 2)
        # Each machine-written CSV line is one sample. Seek near the requested
        # receipt time without scanning an entire two-hour recording on a scrub.
        while high - low > 16384:
            middle = (low + high) // 2
            stream.seek(middle)
            stream.readline()
            line = stream.readline()
            if line and float(line.split(b",")[stamp]) < start:
                low = middle
            else:
                high = middle
        stream.seek(low)
        if low != first:
            stream.readline()
        prior_stamp = prior_segment = None
        for line in stream:
            row = line.rstrip().split(b",")
            received = float(row[stamp])
            if received < start:
                continue
            if received >= start + 2:
                break
            if prior_stamp is None or row[segment] != prior_segment or received - prior_stamp > .18:
                if points:
                    points.append(None)
                at = received - start
            if at < 2:
                points.append([round(at, 5), *[int(row[i]) for i in electrodes]])
            at += 1 / RATE
            prior_stamp, prior_segment = received, row[segment]
    return {"start": start, "points": points}


class TimedRecording:
    def __init__(self, seconds, root, clock):
        if type(seconds) is not int or not 60 <= seconds <= 7200 or seconds % 60:
            raise ValueError("Choose a whole number of minutes from 1 to 120.")
        self.duration = seconds
        self.root, self.clock = root, clock
        self.created = clock()
        self.start = None
        self.file = None
        self.sensors = None
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
        self.samples = self.usable = self.partial = self.clipped_or_flat = 0
        self.band_totals = [0.] * 5
        self.ratio_total, self.ratio_samples = 0., 0
        self.board_last = None
        self.board_detail = "Waiting for a fresh hand-controller telemetry packet."
        self.board_retry = self.created
        self.monitoring = False
        self.hold_since = None
        self.holds = self.resumes = self.target_changes = 0
        self.first_counts = (0, 0, 0)

    def board_ok(self):
        return self.board_last is not None and self.clock() - self.board_last < 4

    def hold(self):
        if self.hold_since is None:
            self.hold_since = self.clock()
            self.holds += 1

    def begin(self, sensor):
        directory = self.root / self.id
        directory.mkdir(parents=True, exist_ok=False)
        self.file = (directory / "samples.csv").open("x", newline="", encoding="ascii")
        self.writer = csv.writer(self.file)
        self.writer.writerow(("block_received_s", "sample_in_block", "TP9", "AF7", "AF8", "TP10", "quality", "segment", "electrodes_used"))
        self.start = self.clock()
        if isinstance(getattr(sensor, "motion", None), MotionSensors):
            self.sensors = SensorRecording(directory, self.start, self.duration)
            sensor.motion.on_packet = self.sensors.packet
        self.first_counts = (sensor.retries, sensor.gaps, sensor.interruptions)
        self.started_utc = datetime.now(timezone.utc).isoformat()
        sensor.on_block = self.block

    def block(self, values, sensor):
        elapsed = self.clock() - self.start
        if elapsed >= self.duration:
            return
        quality = sensor.connection_status
        stamp = f"{elapsed:.4f}"
        segment = sensor.interruptions - self.first_counts[2]
        used = ""
        if quality in ("connected", "partial"):
            used = " ".join(("TP9", "AF7", "AF8", "TP10")[i] for i in sensor.bands.channels)
        self.writer.writerows((stamp, i, *row, quality, segment, used) for i, row in enumerate(values.tolist()))
        self.samples += len(values)
        if quality == "poor_contact":
            self.clipped_or_flat += len(values)
        if quality == "partial":
            self.partial += len(values)
        if quality in ("connected", "partial"):
            self.usable += len(values)
            ratio = sensor.bands.slow_fast_ratio
            if isinstance(ratio, (float, int)) and math.isfinite(ratio):
                self.ratio_total += ratio * len(values)
                self.ratio_samples += len(values)
            for i, db in enumerate(sensor.bands.change_db):
                self.band_totals[i] += db * len(values)

    def status(self):
        elapsed = 0 if self.start is None else min(self.duration, self.clock() - self.start)
        return {"id": self.id, "phase": "checking" if self.start is None else "recording",
                "seconds": self.duration, "elapsed": round(elapsed, 2), "samples": self.samples,
                "board_ok": self.board_ok(), "board_detail": self.board_detail,
                "movement_held": self.hold_since is not None}

    def finish(self, sensor, reason):
        sensor.on_block = None
        result = self.status()
        if self.start is None:
            return {**result, "phase": "did_not_start", "reason": reason}
        try:
            self.file.close()
        finally:
            self.file = None
        elapsed = result["elapsed"]
        sensor_summary = {}
        if self.sensors is not None:
            sensor.motion.on_packet = None
            sensor_summary["sensors"] = self.sensors.finish()
        report = {**result, "phase": "completed" if self.clock() >= self.start + self.duration else "ended_early",
                  **sensor_summary, "reason": reason, "started_utc": self.started_utc, "sample_rate_hz": RATE,
                  "usable_samples": self.usable, "partial_samples": self.partial, "poor_contact_samples": self.clipped_or_flat,
                  "mean_slow_fast_ratio": self.ratio_total / self.ratio_samples if self.ratio_samples else None,
                  "ratio_seconds": self.ratio_samples / RATE,
                  "calibrating_samples": self.samples - self.usable - self.clipped_or_flat,
                  "estimated_missing_seconds": round(max(0., elapsed - self.samples / RATE), 2),
                  "usable_seconds": round(self.usable / RATE, 2),
                  "coverage_percent": round(min(100, 100 * self.usable / RATE / elapsed), 1) if elapsed else 0,
                  "bluetooth_retries": sensor.retries - self.first_counts[0],
                  "packet_gaps": sensor.gaps - self.first_counts[1],
                  "hand_holds": self.holds, "hand_resumes": self.resumes, "target_changes": self.target_changes,
                  "interruptions": sensor.interruptions - self.first_counts[2],
                  "last_issue": sensor.last_issue if sensor.interruptions != self.first_counts[2] else "",
                  "mean_band_db": dict(zip(("delta", "theta", "alpha", "beta", "gamma"),
                      [round(v / self.usable, 2) if self.usable else None for v in self.band_totals]))}
        path = self.root / self.id / "report.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(path)
        return report
