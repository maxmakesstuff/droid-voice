"""droid_voice - a synthesizer for the duck's own BDX-style droid language.

numpy + standard library only, no hardware imports, so the same code runs on a
laptop (authoring WAVs) and on the robot.

    import droid_voice
    audio = droid_voice.say("happy", seed=3)          # float array at droid_voice.SR
    droid_voice.write_wav("happy.wav", audio)

Same mood + seed + energy (+ character) always gives the same audio; a new seed
gives a new utterance in the same mood. The character knobs (see `KNOBS`:
life, grit, legato, warmth, room) change how the voice sounds without changing
what it says:

    droid_voice.say("happy", seed=3, character={"grit": 1.4, "room": 0.3})

The package has no hardware imports: put this folder on the Python path and import it.
"""
import numpy as np

from .blocks import BLOCKS, scanner
from .dsp import KNOBS, SR, Voice
from .phrases import MOODS
from .render import PEAK, finish, to_int16, transpose, warm, write_wav

__all__ = ["SR", "MOODS", "BLOCKS", "KNOBS", "Voice", "say", "block", "scanner_loop", "finish", "to_int16", "write_wav"]

MAX_TRANSPOSE_SEMITONES = 1.5      # at energy 0 / 1; exactly 0 at the neutral 0.5


def _lookup(table, name, kind):
    if name not in table:
        raise ValueError(f"unknown {kind} '{name}' - choose one of: {', '.join(table)}")
    return table[name]


def say(mood, seed=None, energy=0.5, character=None):
    """Render one utterance. `energy` (0..1, clamped) makes it livelier or calmer;
    0.5 is the neutral voice. `seed=None` picks a fresh random utterance.
    `character` is an optional dict of knob values (see KNOBS)."""
    fn = _lookup(MOODS, mood, "mood")
    energy = float(energy)
    energy = 0.5 if energy != energy else min(1.0, max(0.0, energy))   # NaN -> neutral
    v = Voice(seed, **(character or {}))
    y = fn(v, energy)
    y = transpose(y, (energy - 0.5) * 2.0 * MAX_TRANSPOSE_SEMITONES)
    return finish(y, v.warmth, v.room)


def block(name, seed=None, character=None):
    """Render one building block on its own, for auditioning."""
    fn = _lookup(BLOCKS, name, "block")
    v = Voice(seed, **(character or {}))
    return finish(fn(v), v.warmth, v.room)


def scanner_loop(seconds=6.0, seed=None, character=None):
    """The scanner-lamp hum as a seamless loop: the end runs into the start, and
    there is no silence or fade at either end, so a player can repeat the file for
    as long as the lamp is on. (`block("scanner")` is the same sound with a
    beginning and an end, for listening to.) The room knob is ignored - an echo
    would spill over the loop point."""
    v = Voice(seed, **(character or {}))
    y = warm(scanner(v, seconds, loop=True), v.warmth)
    return y * (PEAK / max(float(np.abs(y).max()), 1e-9))
