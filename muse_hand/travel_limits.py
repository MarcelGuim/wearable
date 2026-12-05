"""Operator-verified per-finger limits for recorded CSV playback only.

No automatic probing, motor communication, or claim of measured position.
"""
import json
import math
from pathlib import Path

PATH = Path(__file__).with_name('travel_limits.json')
FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')


def load_limits(path=PATH):
    try:
        data = json.loads(Path(path).read_text())
        if data.get('verified') is not True:
            raise ValueError('Finger travel has not been physically verified.')
        if not isinstance(data.get('verification_note'), str) or not data['verification_note'].strip():
            raise ValueError('Record who checked the limits and when.')
        bounds = []
        for name in FINGERS:
            item = data['fingers'][name]
            enabled = item.get('enabled', True)
            if type(enabled) is not bool:
                raise ValueError('Finger enabled flag must be boolean.')
            if not enabled:
                bounds.append(None)
                continue
            low, high, margin = (item[key] for key in ('min_curl', 'max_curl', 'margin'))
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in (low, high, margin)):
                raise ValueError('Limits must be finite numbers.')
            if not (0 <= low < high <= 1 and 0 <= margin <= .2 and high-low > 2*margin):
                raise ValueError('Invalid observed range or inward margin.')
            bounds.append((low + margin, high - margin))
        if not any(bound is not None for bound in bounds):
            raise ValueError('No verified fingers enabled.')
        return bounds
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError('A complete verified travel_limits.json is required for physical CSV playback.') from error


def status():
    try:
        bounds = load_limits()
        enabled = [name for name, bound in zip(FINGERS, bounds) if bound is not None]
        return {'ready': True, 'bounds': bounds, 'enabled_fingers': enabled, 'message': 'Verified limited playback: ' + ', '.join(enabled)}
    except ValueError as error:
        return {'ready': False, 'message': str(error)}


def clamp_targets(curls, bounds):
    if len(curls) != 5 or len(bounds) != 5 or any(not math.isfinite(x) for x in curls):
        raise ValueError('Invalid finger targets')
    return [None if bound is None else max(bound[0], min(bound[1], value)) for value, bound in zip(curls, bounds)]


def map_targets(normalized, bounds):
    if len(normalized) != 5 or len(bounds) != 5 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in normalized):
        raise ValueError('Invalid normalized targets')
    return [None if bound is None else bound[0] + value * (bound[1] - bound[0])
            for value, bound in zip(normalized, bounds)]
