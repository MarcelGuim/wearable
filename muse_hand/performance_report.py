"""Summarize closed Muse recordings by performance time, independently of hand control."""

import csv
import json
import math
import threading
from functools import lru_cache
from statistics import median

import numpy as np

from live_muse import BandPower, ELECTRODES
from muse_gestures import GestureDetector


PASSAGE = 30
RATE = 256
WINDOW = np.hanning(2 * RATE)
FREQ = np.fft.rfftfreq(len(WINDOW), 1 / RATE)
BINS = [(FREQ >= a) & (FREQ < b) for a, b in BandPower.ranges]
LOCK = threading.Lock()


def blocks(path):
    with path.open(newline="", encoding="ascii") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        stamp, offset, quality, segment = [header.index(k) for k in
                                          ("block_received_s", "sample_in_block", "quality", "segment")]
        cols = [header.index(k) for k in ELECTRODES]
        used = header.index("electrodes_used") if "electrodes_used" in header else None
        block = []
        for row in rows:
            i = int(row[offset])
            if i == 0:
                block = []
            if i != len(block):
                block = []
                continue
            block.append([int(row[c]) for c in cols])
            if i == 15:
                names = row[used].split() if used is not None else ELECTRODES if row[quality] == "connected" else ()
                yield float(row[stamp]), row[segment], row[quality], set(names), np.asarray(block)
                block = []


def typical(values):
    return round(float(median(values)), 3) if values else None


def performance_report(directory):
    eeg = directory / "samples.csv"
    motion = directory / "sensor-timeline.json"
    with LOCK:
        return _summarize(directory, eeg.stat().st_mtime_ns, motion.stat().st_mtime_ns if motion.exists() else None)


@lru_cache(maxsize=8)
def _summarize(directory, eeg_version, motion_version):
    elapsed = json.loads((directory/"report.json").read_text())["elapsed"]
    count = max(1, math.ceil(elapsed/PASSAGE))
    passages = [dict(start=i*PASSAGE, end=min(elapsed,(i+1)*PASSAGE), pulse=[], motion=[],
                     shares=[], engagement=[], blink=0, jaw=0, gesture_blocks=0) for i in range(count)]
    seconds = dict(json.loads((directory/"sensor-timeline.json").read_text())) if motion_version is not None else {}
    for t, point in seconds.items():
        if not 0 <= t < elapsed:
            continue
        part = passages[t//PASSAGE]
        if "gyro" in point:
            part["motion"].append(point["gyro"])
        if "bpm" in point:
            part["pulse"].append(point["bpm"])

    detector = None
    pending = []
    common = set()
    previous_t = previous_segment = None
    prior_passage = None
    timeline = []
    totals = np.zeros(5)
    windows = 0
    channel_samples = dict.fromkeys(ELECTRODES, 0)
    motion_screened = any("gyro" in p for p in seconds.values())
    for t, segment, status, channels, block in blocks(directory/"samples.csv"):
        if not 0 <= t <= elapsed:
            continue
        index = min(count-1, int(t//PASSAGE))
        part = passages[index]
        if status in ("connected", "partial"):
            for electrode in channels.intersection(ELECTRODES):
                channel_samples[electrode] += len(block)
        gap = segment != previous_segment or previous_t is None or not 0 <= t-previous_t <= .25
        previous_t, previous_segment = t, segment
        rotation = seconds.get(int(t), {}).get("gyro")
        eligible = (status in ("connected","partial") and len(channels) >= 2
                    and (not motion_screened or rotation is not None and rotation <= 35))
        if gap or not eligible:
            detector = None
            pending.clear()
            if timeline and timeline[-1] is not None:
                timeline.append(None)
        if not eligible:
            continue
        if detector is None:
            detector = GestureDetector()
        ready_before = detector.thresholds is not None
        before = detector.count
        gesture_block = block
        if len(channels) < len(ELECTRODES):
            gesture_block = block.copy()
            gesture_block[:, [i for i,e in enumerate(ELECTRODES) if e not in channels]] = 0
        detector.feed(gesture_block)
        if ready_before and detector.contact:
            part["gesture_blocks"] += 1
            if detector.count != before:
                if detector.last == "clench":
                    part["jaw"] += 1
                elif detector.last in ("single","double"):
                    part["blink"] += 2 if detector.last == "double" else 1
        if prior_passage != index:
            pending.clear()
        prior_passage = index
        common = common & channels if pending else channels.copy()
        if not pending:
            first_t = t
        pending.append(block)
        if len(pending) < 32:
            continue
        if len(common) >= 2:
            x = np.concatenate(pending)[:,[i for i,e in enumerate(ELECTRODES) if e in common]]
            spectrum = abs(np.fft.rfft((x-x.mean(axis=0))*WINDOW[:,None],axis=0))**2
            p = np.array([spectrum[b].sum(axis=0).mean() for b in BINS])
            total = p.sum()
            if total > 0:
                shares = p/total
                part["shares"].append(shares)
                timeline.append([round((first_t+t)/2, 3), *np.round(shares*100, 2).tolist()])
                totals += shares
                windows += 1
                engagement = BandPower.engagement_index(p)
                if engagement is not None:
                    part["engagement"].append(engagement)
        pending.clear()

    session_engagement = [value for part in passages for value in part["engagement"]]
    for part in passages:
        pulse, motion = part.pop("pulse"), part.pop("motion")
        shares, engagement = part.pop("shares"), part.pop("engagement")
        part.update(bpm=typical(pulse), pulse_s=len(pulse), rotation=typical(motion),
                    motion_s=len(motion), gesture_s=part.pop("gesture_blocks")/16,
                    eeg_s=2*len(shares), engagement=typical(engagement),
                    bands=np.round(np.mean(shares,axis=0)*100,1).tolist() if shares else None)
    return {"elapsed":elapsed, "motion_screened":motion_screened, "passages":passages,
            "engagement": typical(session_engagement), "engagement_seconds": 2*len(session_engagement),
            "band_timeline": timeline, "band_average": np.round(totals*100/windows,2).tolist() if windows else None,
            "band_seconds": 2*windows, "channel_seconds": {k:v/RATE for k,v in channel_samples.items()}}
