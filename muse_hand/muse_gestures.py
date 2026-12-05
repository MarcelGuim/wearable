"""Recognize deliberate eye and jaw artifacts in native 16-sample Muse blocks."""

import numpy as np
import threading
from gesture_calibration import Calibration, Pattern, read_profile, save_profile


class GestureDetector:
    # The Bluetooth reader supplies sixteen 256 Hz samples per block.
    BASELINE = 64
    PAIR_WINDOW = 10

    def __init__(self, personal=False):
        profile = read_profile() if personal else None
        self.pattern = Pattern(profile) if profile else None
        self.calibration = None
        self.contact = False
        self.previous = None
        self.center = None
        self.rest = []
        self.thresholds = None
        self.count = 0
        self.last = None
        self.tick = 0
        self.reset_events()

    def reset_events(self):
        if self.pattern:
            self.pattern.reset()
        self.pending = None
        self.blink = self.jaw = self.quiet = 0
        self.blink_allowed = False
        self.cooldown = 3

    @property
    def ready(self):
        return (self.thresholds is not None and self.quiet >= 4 and self.pending is None
                and not (self.calibration and self.calibration.status()["active"]))

    def start_calibration(self):
        if self.calibration and self.calibration.status()["active"]:
            raise ValueError("Calibration is already running.")
        self.reset_events()
        self.calibration = Calibration()

    def _finish_calibration(self, calibration):
        try:
            settings = calibration.fit()
            if settings:
                save_profile(settings)
                self.pattern = Pattern(settings)
        except Exception:
            calibration.result = {"summary":"Could not finish calibration. Try the prompts again."}

    def _emit(self, name):
        self.last = name
        self.count += 1
        self.reset_events()
        self.cooldown = 12

    def feed(self, block):
        block = np.asarray(block, dtype=float)
        clean = (np.ptp(block,axis=0) >= 2) & ((np.abs(block)>=2047).mean(axis=0) <= .05)
        self.contact = bool(np.any(clean[1:3]) and np.any(clean[[0,3]]))
        means = block.mean(axis=0)
        rough = np.sqrt(np.mean(np.diff(block[:,[0,3]],axis=0)**2,axis=0))
        delta = np.zeros(4) if self.previous is None else means-self.previous
        self.previous = means
        front = np.where(clean[1:3],delta[1:3],0.)
        ears = np.where(clean[[0,3]],rough,0.)
        features = (float(front[0]),float(front[1]),float(np.mean(front)),
                    float(ears[0]),float(ears[1]),float(np.mean(ears))) if self.contact else None
        calibration = self.calibration
        if calibration and not calibration.result:
            if calibration.status()["cue"] != "fitting" and calibration.add(features):
                threading.Thread(target=self._finish_calibration,args=(calibration,),daemon=True).start()
            return
        if not self.contact:
            if self.thresholds is None:
                self.rest.clear()
                self.center = None
            self.reset_events()
            return
        self.tick += 1
        if self.center is None:
            self.center = means.copy()
        shift = means-self.center
        front = shift[1:3][clean[1:3]]
        eye = min(abs(front)) if len(front)==1 or front[0]*front[1] > 0 else 0.
        if eye < 1.15 * np.mean(np.abs(shift[[0,3]][clean[[0,3]]])):
            eye = 0.
        # Fast variation at the ear electrodes is a jaw-muscle cue. The
        # bilateral forehead excursion is a separate, slower eyelid cue.
        muscle = float(np.mean(rough[clean[[0,3]]]))
        if self.thresholds is None:
            self.center += .15*(means-self.center)
            self.rest.append((eye,muscle))
            if len(self.rest) >= self.BASELINE:
                baseline = np.asarray(self.rest)
                med = np.median(baseline, axis=0)
                mad = np.median(np.abs(baseline-med), axis=0)
                self.thresholds = np.maximum.reduce(([20.,10.],med*2.8,med+7*mad))
            return
        if self.pattern:
            s = self.pattern.settings
            eye_ok = clean[s['eye']+1] if s['eye'] in (0,1) else all(clean[1:3])
            jaw_ok = clean[0] if s['jaw']==3 else clean[3] if s['jaw']==4 else all(clean[[0,3]])
            if not (eye_ok and jaw_ok):
                self.contact = False
                self.reset_events()
                return
            event = self.pattern.feed(features)
            self.quiet = self.quiet+1 if self.pattern.pending is None and not self.pattern.jaw_ticks and not self.pattern.eye_high else 0
            if event:
                self.last = event
                self.count += 1
            return
        eyes_active = eye >= self.thresholds[0]
        jaw_active = muscle >= self.thresholds[1]
        if not eyes_active and not jaw_active:
            self.center += .08*(means-self.center)
        else:
            self.center += .015*(means-self.center)
        if self.cooldown:
            self.cooldown -= 1
            self.quiet = 0
            return
        if jaw_active:
            self.pending = None
            self.blink = self.quiet = 0
            self.jaw += 1
            return
        if self.jaw:
            held = self.jaw
            self.jaw = 0
            if 6 <= held <= 40:
                self._emit('clench')
                return
        if eyes_active:
            if self.blink == 0:
                self.blink_allowed = self.quiet >= 2
                if self.pending is not None and self.tick-self.pending > self.PAIR_WINDOW:
                    self._emit('single')
                    return
            self.blink += 1
            self.quiet = 0
            return
        self.quiet += 1
        if self.blink:
            valid = self.blink_allowed and 1 <= self.blink <= 6
            self.blink = 0
            if valid:
                if self.pending is not None:
                    self._emit('double')
                else:
                    self.pending = self.tick
                return
            self.pending = None
        if self.pending is not None and self.tick-self.pending >= self.PAIR_WINDOW:
            self._emit('single')
