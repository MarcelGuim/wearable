"""Recorded band-power visualization with an arbitrary, bounded finger mapping.

This is neither a movement recording nor a trained intent decoder. Reading or
simulating it never imports a board SDK or opens a motor connection.
"""
import bisect
import csv
import math
from pathlib import Path

BANDS = ("delta", "theta", "alpha", "beta", "gamma")
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
CHANNELS = ("TP9", "AF7", "AF8", "TP10")
COLORS = ("#70d9ff", "#ffc857", "#f883a9", "#77df9c", "#c5a5ff")
QUALITY_WINDOW = 5.0


def load_dataset(path):
    """Validate relevant data, preserving source timing and conservative holds."""
    rows = []
    previous = None
    first = None
    last_bad = None
    held = [0.15] * 5
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"time_s", "channels_used"}
        required.update(channel + "_quality" for channel in CHANNELS)
        required.update("avg_" + band + suffix for band in BANDS
                        for suffix in ("_rel", "_rel_5s"))
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Session CSV is missing required timing, quality, or relative-band columns")
        for number, source in enumerate(reader, 2):
            def numeric(key):
                try:
                    value = float(source[key])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Invalid {key} at CSV row {number}") from error
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite {key} at CSV row {number}")
                return value

            stamp = numeric("time_s")
            if stamp < 0 or (previous is not None and stamp <= previous):
                raise ValueError("Session timestamps must be nonnegative and strictly increasing")
            if first is None:
                first = stamp
            elapsed = round(stamp - first, 9)
            features = [numeric("avg_" + band + "_rel") for band in BANDS]
            averages = [numeric("avg_" + band + "_rel_5s") for band in BANDS]
            if any(not 0 <= value <= 1 for value in features + averages):
                raise ValueError("Relative band powers must be between zero and one")
            quality = all(source[channel + "_quality"] == "good" for channel in CHANNELS)
            channels_used = source["channels_used"]
            quality = quality and isinstance(channels_used, str) and set(channels_used.split("+")) == set(CHANNELS)
            gap = previous is not None and stamp - previous > 0.25
            if not quality or gap:
                last_bad = elapsed
            valid = elapsed >= QUALITY_WINDOW and (last_bad is None or elapsed - last_bad > QUALITY_WINDOW)
            reason = ("Waiting for five seconds of clean history" if elapsed < QUALITY_WINDOW
                      else "Holding: noisy, missing-channel, or interrupted five-second history" if not valid
                      else "All four channels clean over the preceding five seconds")
            if valid:
                held = [round(0.15 + 0.30 * value, 9) for value in averages]
            rows.append({"time_s": elapsed, "source_time_s": stamp, "features": features,
                         "average_5s": averages, "finger_curls": list(held),
                         "quality_ok": valid, "reason": reason})
            previous = stamp
    if len(rows) < 2:
        raise ValueError("Session CSV needs at least two samples")
    return {"synthetic": False, "source": "session_4.csv", "duration_seconds": rows[-1]["time_s"],
            "sample_rate_hz": (len(rows) - 1) / rows[-1]["time_s"],
            "window_seconds": QUALITY_WINDOW, "row_count": len(rows),
            "description": "Recorded EEG band powers; arbitrary demonstration mapping, not decoded movement intent.",
            "target_formula": "0.15 + 0.30 * relative band power; hold on invalid quality/history",
            "mapping": [{"feature": band, "finger": finger, "color": color}
                        for band, finger, color in zip(BANDS, FINGERS, COLORS)], "rows": rows}


SESSION_CSV = Path(__file__).resolve().parent.parent / "session_4.csv"
DATASET = load_dataset(SESSION_CSV)


def normalized_rows(rows):
    """Offline clean-sample percentiles; not intended-movement decoding."""
    def quantile(values, q):
        values = sorted(values)
        index = (len(values) - 1) * q
        low, high = math.floor(index), math.ceil(index)
        return values[low] + (values[high] - values[low]) * (index - low)
    good = [row for row in rows if row['quality_ok']]
    bounds = []
    for finger in range(5):
        values = [row['average_5s'][finger] for row in good]
        bounds.append((quantile(values, .1), quantile(values, .9)) if len(values) >= 10 else (0, 0))
    held = [.5] * 5
    for row in rows:
        if row['quality_ok']:
            held = [max(0., min(1., (value - low) / (high-low))) if high-low >= .01 else .5
                    for value, (low, high) in zip(row['average_5s'], bounds)]
        row['normalized'] = list(held)


normalized_rows(DATASET['rows'])
DURATION = DATASET["duration_seconds"]
TIMES = [row["time_s"] for row in DATASET["rows"]]


def sample_at(seconds):
    """Causal zero-order hold: no future/noisy samples enter a current target."""
    if not math.isfinite(seconds):
        raise ValueError("Playback time must be finite")
    index = max(0, min(len(TIMES) - 1, bisect.bisect_right(TIMES, seconds) - 1))
    return DATASET["rows"][index]


def simulate(opened=None, closed=None):
    """Run actual servo scheduler against a fake board, never real hardware.

    Pulse positions are commanded positions, not a physical dynamics model.
    Default endpoints illustrate a maximum permitted travel and are not device
    calibration. Pass read-only loaded device endpoints for a tailored check.
    """
    from hand_control import ServoOutput
    opened = [600] * 5 if opened is None else list(opened)
    closed = [2400] * 5 if closed is None else list(closed)
    if len(opened) != 5 or len(closed) != 5 or any(
            not math.isfinite(v) or not 600 <= v <= 2400 for v in opened + closed):
        raise ValueError("Simulation requires five bounded endpoints per pose")
    writes = []

    class FakeBoard:
        def pwm_servo_set_position(self, duration, positions):
            writes.append({"time_s": round(now, 6), "duration": duration, "positions": positions})

    output = ServoOutput.__new__(ServoOutput)
    output.opened, output.closed = opened, closed
    output.board = FakeBoard()
    output.last, output.next_at, output.speed = None, 0.0, 1.0
    traces = []
    for tick in range(math.ceil(DURATION * 20)):
        now = tick / 20
        row = sample_at(now)
        if row["quality_ok"]:
            output.move(row["finger_curls"], now)
        traces.append({"time_s": now, "target": row["finger_curls"],
                       "pulses": output.last, "quality_ok": row["quality_ok"]})
    max_step = max((abs(b[1] - a[1]) for first, second in zip(writes, writes[1:])
                    for a, b in zip(first["positions"], second["positions"])), default=0)
    return {"physical_simulation": False, "description": "Offline command-scheduler simulation; no motor connection or physical dynamics.",
            "opened": opened, "closed": closed, "writes": writes, "traces": traces,
            "max_step_after_first": max_step,
            "bounds_ok": all(600 <= pulse <= 2400 for write in writes for _, pulse in write["positions"]),
            "wrist_untouched": all(channel in range(1, 6) for write in writes for channel, _ in write["positions"])}
