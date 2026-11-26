"""Scores: phrases written down note by note, played by the synthesizer.

`exact_scores.json` holds, for each named phrase, a list of events - notes with
a pitch curve and a loudness curve, buzzing blocks, stretches of rough chatter -
with their start times. `exact(name)` plays one with the synthesizer's own
voices and finishes it like every other sound. The file contains numbers only,
no audio; `tools/transcribe.py` writes such scores from recordings you supply.
"""
import json
import os

import numpy as np

from .dsp import SR, Voice, fm, tone
from .render import finish

SCORES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exact_scores.json")
_scores = None


def scores():
    """name -> score, read once."""
    global _scores
    if _scores is None:
        try:
            with open(SCORES_FILE) as f:
                _scores = json.load(f)
        except (OSError, ValueError):
            _scores = {}
    return _scores


def play(v, score):
    """A score -> raw audio, using voice `v`."""
    out = np.zeros(1)
    for e in score["events"]:
        at, amp = int(round(e["at_ms"] * SR / 1000.0)), float(e["level"])
        if e["kind"] == "block":
            c = float(e["centre_hz"])
            y = fm(v, [(0.0, c), (1.0, c)], e["ms"], float(e["buzz_hz"]), 6.0, amp, ratio=False, a=4.0, r=9.0, drive=0.3,
                   kick=0.1, air=(c * 4.25, 6.0, 0.36))
        else:
            pts = [(u, hz) for u, hz in e["pitch"]]
            if e["kind"] == "chatter":      # the rough high whistle of the chatter voice
                y = fm(v, pts, e["ms"], 155.0, 2.2, amp, ratio=False, a=5.0, r=10.0, drive=0.4, kick=0.1)
            else:
                y = tone(v, pts, e["ms"], amp, h=(1.0, 0.04), a=5.0, r=10.0, drive=0.5, kick=0.1)
            pos, env = zip(*e["loudness"])
            y = y * np.interp(np.linspace(0.0, 1.0, len(y)), pos, 0.25 + 0.75 * np.array(env))
        if at + len(y) > len(out):
            out = np.concatenate([out, np.zeros(at + len(y) - len(out))])
        out[at:at + len(y)] += y
    return out


def exact(name, character=None):
    """Render the score called `name` (see `scores()`). Always the same audio
    for the same character: the score carries its own seed."""
    table = scores()
    if name not in table:
        raise ValueError(f"unknown score '{name}' - choose one of: {', '.join(table) or '(none - see tools/transcribe.py)'}")
    v = Voice(int(table[name]["seed"]), **(character or {}))
    return finish(play(v, table[name]), v.warmth, v.room)
