"""Shared synthesis helpers. numpy only; everything works on whole arrays.

Two ideas live here besides the plain oscillator helpers:

* `Voice` - one utterance's random sources plus its *character* knobs. The
  phrase (which notes, how long) comes from `v.rng`; the texture (wobble,
  loudness wander) comes from the separate `v.tex`, so turning a character knob
  never changes what is being said, only how it sounds.
* the "alive" helpers (`drift`, `breathe`, `saturate`, `Line`) - a real droid
  voice is never steady: its pitch wanders by a few cents, its loudness swells
  and sags, its overtones bloom when it gets loud, and notes ring into each
  other. Measured on reference recordings: pitch wobble about 13 cents, loudness
  wander about 20-35 % inside a held note, 35-90 % loudness flutter in chatter.
"""
import numpy as np

SR = 44100  # output sample rate; the only place it is defined

# Character knobs: name -> (default, lowest, highest, what it does).
# 1.0 is the tuned voice; 0 switches that trait off (life=grit=legato=warmth=0
# is a perfectly clean, steady synthesizer - what this voice sounded like before).
KNOBS = {
    "life":   (1.0, 0.0, 2.0, "pitch wobble and loudness wander inside every note"),
    "grit":   (1.0, 0.0, 2.0, "loudness flutter and overtones that bloom when loud"),
    "legato": (1.0, 0.0, 2.0, "how much notes ring into each other"),
    "warmth": (0.4, 0.0, 2.0, "rounds off the highs, a little more body"),
    "room":   (0.07, 0.0, 1.0, "a small room around the voice: notes ring on softly (0 = completely dry)"),
    "body":   (1.0, 0.0, 2.0, "the low second voice that hums along under the whistles"),
    "air":    (1.0, 0.0, 2.0, "the fine shimmer high above the buzzing sounds (8-10 kHz)"),
}


class Voice:
    """Random sources and character for one utterance. Unknown attributes fall
    through to the phrase generator, so `v.uniform(...)`, `v.random()`,
    `v.choice(...)` and `v.integers(...)` work as on a numpy Generator."""

    def __init__(self, seed=None, **knobs):
        phrase, texture = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(phrase)
        self.tex = np.random.default_rng(texture)
        for name, (default, lo, hi, _) in KNOBS.items():
            value = knobs.pop(name, default)
            try:
                value = default if value is None or isinstance(value, bool) else float(value)
            except (TypeError, ValueError):
                raise ValueError(f"character knob '{name}' must be a number, not {value!r}") from None
            if value != value:                 # NaN
                value = default
            setattr(self, name, min(hi, max(lo, value)))
        if knobs:
            raise ValueError(f"unknown character knob(s) {sorted(knobs)} - choose from: {', '.join(KNOBS)}")

    def __getattr__(self, name):
        if name in ("rng", "tex") or name.startswith("__"):     # not set up yet (e.g. while being copied)
            raise AttributeError(name)
        return getattr(self.rng, name)

    def character(self):
        return {name: getattr(self, name) for name in KNOBS}


def n(ms):
    """Milliseconds -> sample count (at least 1)."""
    return max(1, int(SR * ms / 1000.0))


def osc(f):
    """Per-sample frequency in Hz -> phase in radians."""
    return 2.0 * np.pi * np.cumsum(f) / SR


def env(N, a_ms=6.0, r_ms=14.0, shape=None):
    """Raised-cosine attack and release, optionally multiplied by a loudness shape."""
    e = np.ones(N)
    a = min(n(a_ms), N // 2)
    r = min(n(r_ms), N // 2)
    if a:
        e[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    if r:
        e[N - r:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(r) / r)
    return e if shape is None else e * shape


def contour(points, N):
    """[(position 0..1, Hz), ...] -> N frequencies, interpolated in log-frequency
    (so a glide sounds even to the ear)."""
    pos, hz = zip(*points)
    return np.exp(np.interp(np.linspace(0.0, 1.0, N), pos, np.log(hz)))


def sil(ms):
    return np.zeros(n(ms))


def cat(*parts):
    return np.concatenate(parts)


# ---- the "alive" helpers ----------------------------------------------------
def wander(v, N, rate, depth=1.0):
    """A smooth random curve around 0 that changes about `rate` times a second,
    with a spread of roughly `depth`. Always draws from the texture source, so
    the amount of randomness used never depends on a knob."""
    k = int(N / SR * rate) + 3
    knots = v.tex.normal(0.0, 1.0, k)
    x = np.linspace(0.0, k - 1.001, N) + v.tex.uniform(0.0, 0.001)
    i = x.astype(int)
    frac = 0.5 - 0.5 * np.cos(np.pi * (x - i))
    return depth * (knots[i] * (1.0 - frac) + knots[i + 1] * frac)


def drift(v, N, cents=20.0, rate=30.0):
    """Pitch factor that wobbles by about `cents` (scaled by the life knob)."""
    return 2.0 ** (v.life * wander(v, N, rate, cents) / 1200.0)


def breathe(v, N, depth=0.22, rate=24.0):
    """Loudness factor around 1 that swells and sags (scaled by the life knob)."""
    return np.clip(1.0 + v.life * wander(v, N, rate, depth), 0.08, 2.2)


def punch(v, N, amount=0.4, tau_ms=28.0):
    """A note that starts a little too loud and settles (scaled by life)."""
    return 1.0 + amount * v.life * np.exp(-np.arange(N) / n(tau_ms))


def saturate(y, drive, bias=0.0):
    """Soft overdrive: quiet stays pure, loud grows overtones - brightness
    follows loudness, the way a small driven speaker or a throat behaves.
    `bias` makes it lopsided, which adds even overtones and a low growl under
    fluttering sounds. Runs at double sample rate so the new overtones do not
    fold back as hiss. A full-scale input stays about full scale."""
    if drive <= 1e-6 or len(y) < 8:
        return y
    M = len(y)
    L = 1 << int(np.ceil(np.log2(M + 64)))
    Y = np.fft.rfft(y, L)
    up = np.fft.irfft(np.concatenate([Y, np.zeros(L // 2)]), 2 * L) * 2.0
    z = np.tanh(drive * up + bias) - np.tanh(bias)
    Z = np.fft.rfft(z)[:L // 2 + 1]
    Z[-1] = 0.0
    Z[:int(70.0 * L / SR) + 1] = 0.0            # drop the offset the lopsidedness creates
    out = np.fft.irfft(Z, L)[:M] * 0.5
    b = abs(bias)
    return out / max(np.tanh(drive + b) - np.tanh(b), np.tanh(drive - b) + np.tanh(b))


def ring_over(v, N, tail):
    """Loudness factor for a note whose last `tail` samples ring past its own
    slot. The legato knob turns that tail down to nothing (0) or up (2); the
    note's length never changes, so timing stays put whatever the knob says."""
    g = np.ones(N)
    tail = min(int(tail), N)
    if tail <= 0 or v.legato == 1.0:
        return g
    level = v.legato if v.legato < 1.0 else 1.0 + 0.8 * (v.legato - 1.0)
    fade = min(n(10.0), N - tail)
    g[N - tail:] = level
    if fade:
        g[N - tail - fade:N - tail] = np.linspace(1.0, level, fade, endpoint=False)
    return g


class Line:
    """A strip of tape that notes are laid onto. Notes may be longer than the
    time they occupy, so their tails ring under whatever comes next."""

    def __init__(self):
        self.buf = np.zeros(0)
        self.pos = 0

    def add(self, y, advance_ms=None, gain=1.0):
        """Lay `y` at the current position, then move on by `advance_ms`
        (default: the full length of `y`)."""
        end = self.pos + len(y)
        if end > len(self.buf):
            self.buf = np.concatenate([self.buf, np.zeros(end - len(self.buf))])
        self.buf[self.pos:end] += gain * y
        self.pos += len(y) if advance_ms is None else n(advance_ms)
        return self

    def rest(self, ms):
        self.pos += n(ms)
        return self

    def back(self, ms):
        self.pos = max(0, self.pos - n(ms))
        return self

    def out(self):
        return self.buf.copy()


def tone(v, points, ms, amp=1.0, h=(1.0, 0.12, 0.05), a=8.0, r=20.0, vib=0.0, drive=1.0, ring=0.0,
         kick=0.4):
    """A sung note following a pitch contour. `h` are overtone levels
    (fundamental first); `vib` is vibrato depth as a fraction of pitch; `drive`
    how hard it is pushed (scaled by grit); `ring` extra ms of tail that the
    legato knob turns up or down; `kick` how much too loud it starts."""
    N = n(ms) + n(ring) if ring else n(ms)
    f = contour(points, N) * drift(v, N)
    if vib:
        f = f * (1.0 + vib * np.sin(2.0 * np.pi * 6.0 * np.arange(N) / SR))
    ph = osc(f)
    y = np.zeros(N)
    for k, g in enumerate(h):
        y += g * np.sin((k + 1) * ph) * breathe(v, N, 0.16 + 0.2 * k, 20.0)
    # now and then a neighbour tone a little higher joins in and makes the note purr
    # (not on low notes, where it would turn into a growl)
    near = np.clip(v.grit * wander(v, N, 5.0, 0.3), 0.0, 0.6) * min(1.0, max(0.0, (f.mean() - 550.0) / 400.0))
    y += h[0] * near * np.sin(osc(f + v.tex.uniform(70.0, 110.0)))
    e = env(N, a, r + ring) * punch(v, N, kick) * breathe(v, N, 0.28) * ring_over(v, N, n(ring) if ring else 0)
    y = y * e
    y = y / max(np.abs(y).max(), 1e-9)
    return amp * saturate(y, drive * v.grit)


def fm(v, points, ms, mod, index, amp=1.0, ratio=True, a=8.0, r=20.0, drive=0.4, ring=0.0, kick=0.3, shape=None,
       air=None):
    """A note made the way the real droid voice is made: one tone (`points`, a
    pitch contour like in `tone`) whose pitch is shaken very fast by a second
    one. `mod` is that second tone - a fraction of the note's pitch when `ratio`
    is true (0.4 gives a hollow, vowel-like 'aah'), otherwise a fixed rate in Hz
    (around 150 gives a dense buzz). `index` is how hard it shakes: 0.2 is nearly
    pure, 1-2 is rich, 6 is a wide block of sound. It may be a number or a list of
    (position, value) points. Grit scales it down to half (0) or up (2).
    `air` = (Hz, index, level) adds the shimmer: a faint copy of the note far up
    high, shaken by the same second tone; the air knob sets how much."""
    N = n(ms) + n(ring) if ring else n(ms)
    u = np.linspace(0.0, 1.0, N)
    f = contour(points, N) * drift(v, N)
    fmod = f * mod if ratio else mod * drift(v, N, 12.0)
    idx = np.interp(u, *zip(*index)) if isinstance(index, (list, tuple)) else float(index)
    idx = idx * (0.5 + 0.5 * min(v.grit, 2.0))
    wobble = np.sin(osc(fmod) + v.tex.uniform(0.0, 6.28))
    y = np.sin(osc(f) + idx * wobble)
    e = env(N, a, r + ring) * punch(v, N, kick) * breathe(v, N, 0.22) * ring_over(v, N, n(ring) if ring else 0)
    if shape is not None:
        e = e * np.interp(u, *zip(*shape))
    y = y * e
    y = saturate(y / max(np.abs(y).max(), 1e-9), drive * v.grit)
    if air:
        hz, air_index, level = air
        y = y + min(v.air, 2.0) * level * e * np.sin(osc(hz * f / f.mean()) + air_index * wobble)
    return amp * y
