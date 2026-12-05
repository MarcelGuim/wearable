"""Learn blink polarity, amplitude and spacing from visually cued Muse samples."""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


PROFILE = Path(__file__).with_name("muse_gesture_profile.json")
CUES = ("rest","single","double","clench","double","clench","single","clench","single","double",
        "rest","single","clench","double")
PAUSE, ACTIVE = 24, 50  # 16 sensor blocks per second


class Pattern:
    def __init__(self, settings):
        self.settings = settings
        self.reset()

    def reset(self):
        self.time = 0
        self.last_eye = -100
        self.pending = None
        self.eye_high = False
        self.jaw_ticks = self.jaw_release = self.mute = 0

    def step(self, eye, muscle):
        self.time += 1
        high = eye >= self.settings["eye_threshold"]
        edge = high and not self.eye_high
        self.eye_high = high
        if muscle >= self.settings["jaw_threshold"]:
            self.jaw_ticks += 1
            self.jaw_release = 0
        elif self.jaw_ticks:
            self.jaw_release += 1
            if self.jaw_release >= 2:
                length = self.jaw_ticks
                self.jaw_ticks = self.jaw_release = 0
                if 5 <= length <= 45:
                    self.pending = None
                    self.mute = 6
                    return "clench"
        if self.jaw_ticks >= 4:
            self.pending = None
            return
        if self.mute:
            self.mute -= 1
            return
        if self.pending is not None and self.time-self.pending > self.settings["window"]:
            self.pending = None
            return "single"
        if edge and self.time-self.last_eye >= 4:
            self.last_eye = self.time
            if self.pending is not None:
                self.pending = None
                self.mute = 5
                return "double"
            self.pending = self.time

    def feed(self, row):
        if row is None:
            self.reset()
            return
        s = self.settings
        return self.step(s["sign"]*row[s["eye"]], row[s["jaw"]])


def read_profile():
    try:
        p = json.loads(PROFILE.read_text())
        if (p["eye"] in (0,1,2) and p["jaw"] in (3,4,5) and p["sign"] in (-1,1)
                and 8 <= p["window"] <= 16 and all(math.isfinite(p[k]) and p[k] > 0 for k in ("eye_threshold","jaw_threshold"))):
            return p
    except (OSError, ValueError, KeyError, TypeError):
        pass


def save_profile(settings):
    with NamedTemporaryFile(mode="w", dir=PROFILE.parent, delete=False) as out:
        json.dump(settings,out)
    os.replace(out.name,PROFILE)


class Calibration:
    def __init__(self):
        self.tick = 0
        self.trials = [[] for _ in CUES]
        self.result = None

    def status(self):
        if self.result:
            return {"active":False, **self.result}
        if self.tick >= len(CUES)*(PAUSE+ACTIVE):
            return {"active":True,"cue":"fitting","number":len(CUES),"total":len(CUES)}
        i, t = divmod(self.tick, PAUSE+ACTIVE)
        return {"active":True,"cue":CUES[i] if t >= PAUSE else "pause",
                "number":i+1,"total":len(CUES)}

    def add(self, row):
        i = self.tick // (PAUSE+ACTIVE)
        self.trials[i].append(row)
        self.tick += 1
        return self.tick == len(CUES)*(PAUSE+ACTIVE)

    def fit(self):
        # Keep the last example of each gesture out of parameter selection.
        training = list(zip(CUES[:10],self.trials[:10]))
        validation = list(zip(CUES[10:],self.trials[10:]))
        quiet = [r for name,trial in training for j,r in enumerate(trial) if r is not None
                 and (name == "rest" or 5 <= j < PAUSE-2)]
        if len(quiet) < 60 or any(sum(r is not None for r in t[PAUSE:]) < ACTIVE*.75 for t in self.trials):
            self.result = {"summary":"Too many missing samples. Reseat the forehead and ear contacts and repeat the prompts."}
            return None
        rest = np.asarray(quiet)
        # Rank eye candidates by single-versus-pair timing across all cued
        # examples. Use one signed leading edge so a blink's return to rest
        # cannot count as the second blink.
        eyes = []
        for column in (0,1,2):
            for sign in (-1,1):
                peaks = [max([sign*r[column] for r in t[PAUSE:] if r is not None],default=0)
                         for name,t in training if name in ("single","double")]
                floor = max(4., float(np.quantile(sign*rest[:,column],.95))*1.15)
                for fraction in (.23,.38,.55,.72):
                    threshold = max(floor,float(np.median(peaks))*fraction)
                    for window in (9,12,15):
                        p=dict(eye=column,sign=sign,eye_threshold=threshold,window=window,jaw=5,jaw_threshold=1e10)
                        score = sum(_matches(p,n,t) for n,t in training if n != "clench")
                        eyes.append((score,p))
        eyes.sort(key=lambda item:item[0],reverse=True)
        best = None
        for _,eye in eyes[:12]:
            for column in (3,4,5):
                levels = [float(np.quantile([r[column] for r in t[PAUSE:] if r is not None],.85))
                          for n,t in training if n=="clench"]
                floor = max(5.,float(np.quantile(rest[:,column],.95))*1.15)
                for fraction in (.28,.45,.65):
                    p = dict(eye,jaw=column,jaw_threshold=max(floor,float(np.median(levels))*fraction))
                    hits = [_matches(p,n,t) for n,t in training]
                    score = sum(hits) + int(hits[0])  # Prefer a quiet rest window.
                    if best is None or score > best[0]:
                        best = score,p,hits
        _,p,hits = best
        checks = [_matches(p,n,t) for n,t in validation]
        labels = {"rest":"Rest","single":"Single blink","double":"Double blink","clench":"Jaw clench"}
        scores = []
        for name in ("single","double","clench","rest"):
            relevant = [hit for (n,_),hit in zip(training+validation,hits+checks) if n==name]
            scores.append(f"{labels[name]} {sum(relevant)}/{len(relevant)}")
        accepted = all(checks) and hits[0] and all(sum(hit for (n,_),hit in zip(training,hits) if n==name)>=2
                                                   for name in ("single","double","clench"))
        self.result = {"summary":("Personal settings saved. " if accepted else "Calibration needs another try. ")
                       +" · ".join(scores),"accepted":bool(accepted)}
        return p if accepted else None


def _matches(settings, label, rows):
    detector = Pattern(settings)
    events = []
    for i,row in enumerate(rows):
        event = detector.feed(row)
        if event:
            events.append(event if i >= PAUSE else "early")
    return events == ([] if label == "rest" else [label])
