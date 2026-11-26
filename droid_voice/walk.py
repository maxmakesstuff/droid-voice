"""The walking sound: the motor whine of each step, with its bright accent.

Rebuilt from a noisy recording of a walking robot by stacking about 60 walking
cycles, so that the surrounding noise averaged out and the repeating motor
sound remained. What was measured:

- one short whine per step; two steps (left, right) make one cycle of ~0.72 s
  at normal pace (0.36 s per step); slow walking ~0.45 s, fast ~0.25 s per step
- the whine is a stack of fixed partials: 668 Hz (the loudest), 1098 Hz (-3 dB),
  1550 Hz (-8), 2218 Hz (-4) and a quiet 345 Hz below (-10)
- into each step the pitch climbs from about 0.9 x to its full value over
  ~120 ms while it gets louder, holds ~100 ms, and stops
- as the whine peaks, a bright accent sets in and outlasts it by ~0.1 s. The
  recording shows energy from 2.6 to 10 kHz there (about -8 dB at 3-5 kHz,
  -10 dB around a note near 5.6 kHz, -14 dB at 6-8 kHz). Built as a hiss at
  those levels it sounded like a small crash on every step (the owner's ear),
  so it is built from high notes - overtones at 5, 6.8 and 8.3 x the whine -
  with only a breath of hiss. They rise and fall with the loud part of the
  whine and end with it: left ringing after the whine they sounded like a
  screech at the end of every step. It is what makes the walk bob
  along instead of drone.
- the other foot's whine sits about 4 % higher and is a little softer
- walking faster does not speed the sound up like a tape: the steps come closer
  together and get shorter; the pitch rises only a few percent
- the motors never fall silent between steps: a steady bed of motor noise runs
  underneath, 7-11 dB below the loud part of a step - even from 500 Hz to 3 kHz,
  about 12 dB less from 3 to 8 kHz - with faint steady tones in it near 610, 996
  and 1755 Hz (the whine's partials at their lower, resting pitch). Without it
  the walk sounds like separate beeps; with it, like a machine that is running.
- turning on the spot is a different sound: no accented steps, but one
  continuous whine at the resting pitch - tones near 600, 735, 990, 1290, 2430,
  3990 and 5700 Hz that waver by a few percent - whose loudness swells loosely
  about three times a second, over a bed some 4 dB stronger than when walking.
"""
import numpy as np

from .dsp import SR, Voice, breathe, drift, n, osc, saturate
from .render import PEAK, finish, warm

# (pitch as a multiple of the main partial, level)
PARTIALS = ((0.517, 0.30), (1.0, 1.0), (1.644, 0.70), (2.32, 0.40), (3.32, 0.62))
MAIN_HZ = 668.0
NORMAL_STEP_MS = 360.0
ACCENT_TAIL_MS = 40.0
PACES = (("slow", 450.0), ("normal", 360.0), ("brisk", 300.0), ("fast", 250.0))


def _noise(v, N, bumps):
    """Noise shaped into soft bands: bumps = (centre Hz, width Hz, level), ..."""
    spec = np.fft.rfft(v.tex.normal(0.0, 1.0, N))
    hz = np.fft.rfftfreq(N, 1.0 / SR)
    spec *= sum(g * np.exp(-0.5 * ((hz - c) / w) ** 2) for c, w, g in bumps)
    y = np.fft.irfft(spec, N)
    return y / max(np.abs(y).max(), 1e-9)


def step(v, step_ms=NORMAL_STEP_MS, side=0, level=1.0):
    """One step: the whine and its bright accent. `side` 0/1 = the two feet.
    The result is a little longer than the whine (the accent rings on)."""
    pace = NORMAL_STEP_MS / step_ms
    f0 = MAIN_HZ * pace ** 0.1 * (1.04 if side else 1.0) * (1.0 + v.uniform(-0.012, 0.012))
    whine_ms = min(235.0, 0.64 * step_ms) * (1.0 + v.uniform(-0.05, 0.05))
    W = n(whine_ms)
    N = W + n(ACCENT_TAIL_MS)
    u = np.arange(N) / float(W)                         # 0..1 across the whine, beyond 1 in the tail
    # the pitch climbs into the step, then holds
    f = f0 * np.interp(u, [0.0, 0.25, 0.5, 0.58, 1.0], [0.885, 0.92, 0.985, 1.0, 1.0]) * drift(v, N, 9.0, 40.0)
    y = np.zeros(N)
    for ratio, a in PARTIALS:
        # a motor does not sing cleanly: every partial trembles fast in pitch and loudness
        rough = drift(v, N, 22.0, 110.0) * (1.0 + v.uniform(-0.004, 0.004))
        y += a * np.sin(osc(f * ratio * rough) + v.tex.uniform(0.0, 6.28)) * breathe(v, N, 0.5, 140.0)
    # ... and it whirrs: a breath of noise around the partials
    whirr = _noise(v, N, ((3.2 * f0, 420.0, 1.0), (1.65 * f0, 220.0, 0.5), (f0, 150.0, 0.35)))
    y = y / max(np.abs(y).max(), 1e-9) + 0.55 * whirr
    # quiet while it climbs, loud while it holds, then gone
    y = y * np.interp(u, [0.0, 0.08, 0.42, 0.56, 0.9, 1.0], [0.0, 0.28, 0.34, 1.0, 0.85, 0.0]) * breathe(v, N, 0.12, 12.0)
    y = saturate(y / max(np.abs(y).max(), 1e-9), 0.7 * v.grit, bias=0.1)
    # the bright accent: sets in as the whine peaks, outlasts it. It is made of high *notes* (overtones of
    # the whine at about 3.3, 4.5 and 5.6 kHz) with only a breath of hiss - a loud hiss sounds like a crash.
    notes = np.zeros(N)
    for ratio, a in ((5.0, 1.0), (6.8, 0.5), (8.3, 0.6)):
        notes += a * np.sin(osc(ratio * f * drift(v, N, 8.0, 25.0)) + v.tex.uniform(0.0, 6.28)) * breathe(v, N, 0.2, 20.0)
    hiss = _noise(v, N, ((3500.0, 800.0, 1.0), (5600.0, 450.0, 0.5), (7200.0, 900.0, 0.5), (9000.0, 900.0, 0.3)))
    # they rise and fall together with the loud part of the whine and are gone when it is: high notes left
    # ringing on their own after the whine sound like a screech
    swell = np.interp(u, [0.0, 0.45, 0.62, 0.86, 1.0, 1.12], [0.0, 0.0, 1.0, 0.8, 0.12, 0.0]) ** 1.5
    y = y + min(v.air, 2.0) * swell * (0.11 * notes + 0.05 * hiss)
    return level * (0.72 if side else 1.0) * y


BED_LEVEL = 0.19           # the bed's loudness against a step whose loud part peaks near 1 (about -9 dB)
TURN_TONES = ((1.0, 0.55), (1.225, 0.35), (1.65, 0.5), (2.15, 0.6), (4.05, 0.7), (6.65, 0.4), (9.5, 0.18))
REST_HZ = 600.0            # the whine's resting pitch (0.9 x its pitch in a step)


def _seamless(make, N):
    """`make(M)` renders M samples; returns N of them whose end runs into the start."""
    X = n(400.0)
    y = make(N + X)
    w = np.sin(0.5 * np.pi * np.arange(X) / X)
    y[:X] = y[:X] * w + y[N:] * np.sqrt(1.0 - w ** 2)
    return y[:N]


def bed(v, N, strong=False):
    """The steady motor noise under everything, `N` samples, at a loudness of 1
    (root mean square). `strong` is the fuller version heard while turning."""
    noise = _noise(v, N, ((700.0, 300.0, 0.6), (1100.0, 400.0, 0.7), (1700.0, 500.0, 1.0), (2500.0, 600.0, 1.0),
                          (4000.0, 1200.0, 0.5), (6500.0, 1500.0, 0.42)))
    noise = noise * breathe(v, N, 0.25, 9.0)
    tones = np.zeros(N)
    for hz, a in ((610.0, 1.0), (996.0, 0.7), (1755.0, 0.5)):
        tones += a * np.sin(osc(hz * drift(v, N, 25.0, 3.0)) + v.tex.uniform(0.0, 6.28)) * breathe(v, N, 0.4, 5.0)
    y = noise / np.sqrt((noise ** 2).mean()) + (0.25 if strong else 0.45) * tones / np.sqrt((tones ** 2).mean())
    return y / np.sqrt((y ** 2).mean())


def steps(v, count=8, step_ms=NORMAL_STEP_MS, loop=False, with_bed=True):
    """`count` steps in a row over the motor bed. With `loop=True` the result
    is exactly count x step_ms long and repeats seamlessly (use an even count)."""
    N = int(round(count * step_ms * SR / 1000.0))
    pad = n(600.0)
    out = np.zeros(N + pad)
    for i in range(count):
        y = step(v, step_ms, i % 2, v.uniform(0.9, 1.0))
        at = int(round(i * step_ms * SR / 1000.0))
        out[at:at + len(y)] += y[:len(out) - at]
    if loop:
        out[:pad] += out[N:]                             # anything past the end wraps round to the start
    out = out[:N]
    under = _seamless(lambda M: bed(v, M), N) if loop else bed(v, N)     # (always drawn, so with_bed changes nothing else)
    return out + BED_LEVEL * under if with_bed else out


def turn(v, seconds=2.0, loop=False):
    """Turning on the spot: one continuous, wavering whine at the resting
    pitch, swelling loosely about three times a second, over a fuller bed."""
    N = int(SR * min(30.0, max(0.5, float(seconds))))

    def make(M):
        t = np.arange(M) / SR
        f = REST_HZ * (1.0 + v.uniform(-0.015, 0.015)) * drift(v, M, 35.0, 2.5)       # wavers by a few percent
        y = np.zeros(M)
        for ratio, a in TURN_TONES:
            rough = drift(v, M, 22.0, 110.0) * drift(v, M, 12.0, 1.5)                 # each tone also strays on its own
            y += a * np.sin(osc(f * ratio * rough) + v.tex.uniform(0.0, 6.28)) * breathe(v, M, 0.5, 140.0) * breathe(v, M, 0.5, 4.0)
        y = y / max(np.abs(y).max(), 1e-9) + 0.5 * _noise(v, M, ((2.2 * REST_HZ, 500.0, 1.0), (4.0 * REST_HZ, 600.0, 0.8), (REST_HZ, 200.0, 0.4)))
        rate = v.uniform(2.7, 3.3)
        swell = 0.55 + 0.45 * np.sin(2.0 * np.pi * rate * t + v.uniform(0.0, 6.28)) * breathe(v, M, 0.6, 2.0)
        y = saturate(y / max(np.abs(y).max(), 1e-9) * np.clip(swell, 0.12, 1.0), 0.7 * v.grit, bias=0.1)
        return 0.6 * y + 1.6 * BED_LEVEL * bed(v, M, strong=True)

    if loop:
        return _seamless(make, N)
    y = make(N)
    fade = n(120.0)
    y[:fade] *= np.linspace(0.0, 1.0, fade) ** 2
    y[-fade:] *= np.linspace(1.0, 0.0, fade) ** 2
    return y


def turn_block(v):
    """Two seconds of turning, for listening (registered as block 'turn')."""
    return turn(v, 2.0)


def walk_block(v):
    """Eight steps at a normal pace, for listening (registered as block 'walk')."""
    return steps(v, 8, NORMAL_STEP_MS * (1.0 + v.uniform(-0.04, 0.04)))


def walk_loop(step_ms=NORMAL_STEP_MS, cycles=4, seed=None, character=None):
    """A seamless walking loop: `cycles` left+right pairs at `step_ms` per step
    (150-800). No silence or fade at the ends - play it on repeat. The room knob
    is ignored (an echo would spill over the loop point)."""
    step_ms = min(800.0, max(150.0, float(step_ms)))
    v = Voice(seed, **(character or {}))
    y = warm(steps(v, 2 * min(32, max(1, int(cycles))), step_ms, loop=True), v.warmth)
    return y * (PEAK / max(float(np.abs(y).max()), 1e-9))


def turn_loop(seconds=4.0, seed=None, character=None):
    """A seamless turning loop - play it on repeat while the robot turns on the spot."""
    v = Voice(seed, **(character or {}))
    y = warm(turn(v, seconds, loop=True), v.warmth)
    return y * (PEAK / max(float(np.abs(y).max()), 1e-9))


def motor_bed_loop(seconds=4.0, seed=None, character=None, level_db=-12.0):
    """The motor bed alone, as a seamless loop, already turned down to sit under
    single steps (`level_db` below full scale). On a robot that triggers
    `walk_step` per foot contact, play this on repeat for as long as it moves."""
    v = Voice(seed, **(character or {}))
    N = int(SR * min(30.0, max(1.0, float(seconds))))
    y = warm(_seamless(lambda M: bed(v, M), N), v.warmth)
    return y * (PEAK * 10.0 ** (level_db / 20.0) / max(float(np.abs(y).max()), 1e-9))


def walk_step(side=0, seed=None, step_ms=NORMAL_STEP_MS, character=None):
    """One single step (side 0 = left, 1 = right), finished like any other
    sound but dry. Trigger one per foot contact on the robot: that keeps sound
    and feet together at any speed."""
    v = Voice(seed, **(character or {}))
    return finish(step(v, step_ms, 1 if side else 0), v.warmth, 0.0)
