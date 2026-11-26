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
from .compose import STATES, compose
from .exact import exact, scores
from .walk import motor_bed_loop, turn_loop, walk_loop, walk_step
from .dsp import KNOBS, SR, Voice
from .phrases import MOODS
from .render import PEAK, finish, to_int16, transpose, warm, write_wav

__all__ = ["SR", "MOODS", "STATES", "BLOCKS", "KNOBS", "Voice", "say", "express", "block", "exact", "scores", "walk_loop", "walk_step", "turn_loop", "motor_bed_loop", "scanner_loop", "finish", "to_int16", "write_wav"]

MAX_TRANSPOSE_SEMITONES = 1.5      # at energy 0 / 1; exactly 0 at the neutral 0.5


def _lookup(table, name, kind):
    if name not in table:
        raise ValueError(f"unknown {kind} '{name}' - choose one of: {', '.join(table)}")
    return table[name]


def say(mood, seed=None, energy=0.5, character=None):
    """Render one utterance: `mood` is a mood (MOODS) or a state (STATES - the
    composer's lively phrases; where a name exists in both, the mood wins - ask
    for the state with `express`). `energy` (0..1, clamped) makes it livelier or calmer;
    0.5 is the neutral voice. `seed=None` picks a fresh random utterance.
    `character` is an optional dict of knob values (see KNOBS)."""
    if mood in STATES and mood not in MOODS:       # a state from the composer (see compose.py)
        fn = lambda v, energy: compose(v, mood, energy)     # noqa: E731
    else:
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


def express(state, seed=None, energy=0.5, character=None):
    """Render one phrase for a robot state (see STATES): the composer's lively,
    layered way of talking. Same arguments and guarantees as `say`."""
    if state not in STATES:
        raise ValueError(f"unknown state '{state}' - choose one of: {', '.join(STATES)}")
    energy = float(energy)
    energy = 0.5 if energy != energy else min(1.0, max(0.0, energy))
    v = Voice(seed, **(character or {}))
    y = transpose(compose(v, state, energy), (energy - 0.5) * 2.0 * MAX_TRANSPOSE_SEMITONES)
    return finish(y, v.warmth, v.room)
