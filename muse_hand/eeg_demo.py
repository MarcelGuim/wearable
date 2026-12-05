"""Synthetic artifact-feature demonstration, NOT recorded EEG or intent decoding."""

import csv
import io
import math
from collections import deque


RATE = 20
WINDOW = 5.0
DURATION = 10.0
FEATURES = ("blink", "jaw_clench", "brow_tension", "left_temple_tension", "right_temple_tension")
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
COLORS = ("#70d9ff", "#ffc857", "#f883a9", "#77df9c", "#c5a5ff")


def make_dataset():
    histories = [deque(maxlen=int(RATE * WINDOW)) for _ in FEATURES]
    rows = []
    for tick in range(-int(RATE * WINDOW), int(RATE * DURATION) + 1):
        seconds = tick / RATE
        raw = []
        for index in range(len(FEATURES)):
            center = 0.8 + index * 1.25
            envelope = math.exp(-((seconds - center) / 0.95) ** 4) if seconds >= 0 else 0.0
            baseline = 0.04 + 0.015 * math.sin(2 * math.pi * (0.8 + index * 0.1) * seconds + index)
            value = max(0.0, min(1.0, baseline + 0.92 * envelope))
            raw.append(round(value, 6))
            histories[index].append(value)
        averaged = [sum(history) / len(history) for history in histories]
        targets = [min(0.65, max(0.15, 0.15 + 1.5 * max(0, value - 0.04))) for value in averaged]
        rows.append({"time_s": seconds, "features": raw,
                     "average_5s": [round(value, 6) for value in averaged],
                     "finger_curls": [round(value, 6) for value in targets],
                     "warmup": seconds < 0})
    return {"synthetic": True, "sample_rate_hz": RATE, "window_seconds": WINDOW,
            "duration_seconds": DURATION, "warmup_seconds": WINDOW,
            "description": "Synthetic normalized artifact features, not raw Muse EEG, not medical data or validated intent decoding.",
            "mapping": [{"feature": feature, "finger": finger, "color": color}
                        for feature, finger, color in zip(FEATURES, FINGERS, COLORS)],
            "target_formula": "clamp(0.15 + 1.5 * max(0, average_5s - 0.04), 0.15, 0.65)",
            "rows": rows}


DATASET = make_dataset()
PLAYBACK = [row for row in DATASET["rows"] if not row["warmup"]]


def targets_at(seconds):
    if not math.isfinite(seconds):
        raise ValueError("Playback time must be finite")
    position = max(0.0, min(DURATION, seconds)) * RATE
    index = min(int(position), len(PLAYBACK) - 1)
    next_index = min(index + 1, len(PLAYBACK) - 1)
    fraction = position - index
    return [first + fraction * (second - first)
            for first, second in zip(PLAYBACK[index]["finger_curls"], PLAYBACK[next_index]["finger_curls"])]


def csv_data():
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["synthetic", "warmup", "time_s"] + list(FEATURES)
                    + [name + "_ma5s" for name in FEATURES]
                    + [name.lower() + "_curl" for name in FINGERS])
    for row in DATASET["rows"]:
        writer.writerow([1, int(row["warmup"]), row["time_s"]] + row["features"]
                        + row["average_5s"] + row["finger_curls"])
    return stream.getvalue().encode("utf-8")


if __name__ == "__main__":
    from pathlib import Path

    destination = Path(__file__).with_name("sample_muse_demo.csv")
    destination.write_bytes(csv_data())
    print(f"Wrote {len(DATASET['rows'])} synthetic rows to {destination}")