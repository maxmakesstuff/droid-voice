"""The building blocks of the droid voice.

Every function takes a `dsp.Voice` first and returns a mono float array at
dsp.SR with a peak of roughly 1. The pitches and timings in here were tuned by
ear (see docs/design.md); change them
only by listening.

What keeps this sounding like a creature and not a machine: nothing is steady.
Pitch wanders by a few cents, loudness swells and sags inside every note,
chatter flutters deeply in loudness at its buzz rate, loud moments grow
overtones, and notes ring into each other instead of stopping dead. How much of
each is set by the Voice's character knobs (life, grit, legato).
"""
import numpy as np

from .dsp import SR, Line, breathe, drift, env, fm, n, osc, punch, ring_over, saturate, tone, wander


def _jit(v, pct):
    """A random factor within +-pct percent."""
    return 1.0 + v.uniform(-pct, pct) / 100.0


# ---- the second voice ---------------------------------------------------------
def _under(v, points, ms, amp=1.0, level=0.63, r=20.0, ring=0.0):
    """The low second voice under a whistled note: a soft, nearly pure tone about
    three octaves below it (an eighth of its pitch; under lower notes it stays
    around 200 Hz). In the real voice it is almost as loud as the whistle, which
    is a large part of why that voice sounds full. The body knob sets its level."""
    top = max(f for _, f in points)
    div = 8.0 if top > 1700.0 else 6.8
    y = tone(v, [(u, max(f / div, 150.0)) for u, f in points], ms, level * amp, h=(1.0, 0.04), a=10.0, r=r,
             drive=0.4, ring=ring, kick=0.2)
    return min(v.body, 2.0) * y


# ---- chatter: the "talking" -------------------------------------------------
# Two whistles sharing one modulator, like a songbird's two-part voice: a nearly
# pure low whistle (~845 Hz) and a rough, fluttering high whistle (~3.9 kHz).
# The modulator also pinches the loudness, deeply - that flutter is the grit.
def chat_syl(v, ms, lo, hi, fm=150.0, idx_hi=2.2, idx_lo=0.18, mix=0.6, amp=1.0, accent=False, lean=0.0):
    """One chatter syllable. `lo`/`hi` are (start, end) Hz of the two whistles,
    `fm` the flutter rate in Hz, `idx_*` how deep the flutter bends the pitch,
    `mix` the level of the high whistle, `lean` how many of the `ms` lean into
    the following gap (the legato knob turns that part up or down). An accent opens with ~40 ms of faster,
    deeper flutter and is pushed hard enough to light up the whole spectrum."""
    N = n(ms)
    u = np.linspace(0.0, 1.0, N)
    t = np.arange(N) / SR
    slow = 1.0 + 0.006 * np.sin(2.0 * np.pi * v.uniform(4.0, 7.0) * t + v.uniform(0.0, 6.0))
    swell_pow = v.uniform(0.5, 1.1)
    attack, release = v.uniform(14.0, 30.0), v.uniform(28.0, 55.0)
    depth = v.uniform(0.55, 1.0)                  # how deeply the flutter pinches the loudness
    third = v.random() < 0.35                     # sometimes a second high whistle joins
    third_ratio = v.uniform(0.80, 0.86)
    wob = drift(v, N)

    fmod = np.full(N, float(fm))
    ih = np.full(N, float(idx_hi))
    il = np.full(N, float(idx_lo))
    if accent:
        k = np.exp(-np.arange(N) / n(22))
        fmod = fm + (270.0 - fm) * k
        ih = idx_hi + 2.0 * k
        il = idx_lo + 0.9 * k
    m = np.sin(osc(fmod * slow * wob))

    f_lo = np.exp(np.interp(u, [0.0, 0.35, 1.0], np.log([lo[0], lo[1], lo[1] * 0.985]))) * slow * wob
    f_hi = np.exp(np.interp(u, [0.0, 1.0], np.log(hi))) * slow * wob
    low = np.sin(osc(f_lo) + il * m) * breathe(v, N, 0.18)
    high = np.sin(osc(f_hi) + ih * m) * breathe(v, N, 0.3)
    extra = np.sin(osc(f_hi * third_ratio) + 0.6 * ih * m) * breathe(v, N, 0.45, 9.0)
    if third:
        high = high + 0.55 * extra

    d = np.clip(depth * v.grit * breathe(v, N, 0.25, 8.0), 0.0, 0.97)
    pulse = (0.5 + 0.5 * m) ** 1.5
    flutter_hi = 1.0 - d * (1.0 - pulse)
    flutter_lo = 1.0 - 0.55 * d * (1.0 - pulse)
    y = (low * flutter_lo + mix * high * flutter_hi) / (1.0 + mix * (1.55 if third else 1.0))

    swell = (0.35 + 0.65 * np.sin(np.pi * u ** swell_pow)) * punch(v, N, 0.25)
    y = y * env(N, attack, release, swell)
    y = y / max(np.abs(y).max(), 1e-9) * ring_over(v, N, n(lean) if lean else 0)
    drive = (3.4 if accent else 0.25 + 0.9 * amp) * v.grit
    # part of the flutter is put back after the overdrive, which otherwise irons it flat
    out = amp * saturate(y, drive, bias=0.15) * (1.0 - 0.35 * d * (1.0 - pulse))
    if accent:      # accents sparkle: a faint, rough copy of the low whistle far up (its fifth overtone)
        shine = np.sin(5.0 * osc(f_lo) + ih * m) * env(N, attack, release, swell) * flutter_hi
        out = out + min(v.air, 2.0) * 0.3 * amp * shine
    return out


def chatter(v, n_syl=9, tempo=1.0, accent_p=0.16):
    """A run of chatter syllables (about 7 per second at tempo 1). The first
    syllable is always accented; later ones with probability `accent_p`. The low
    whistle hums on quietly between syllables, so the run is one breath."""
    line = Line()
    base = v.uniform(0.97, 1.03)
    marks = []                                    # (sample position, low-whistle Hz) for the hum
    for i in range(max(1, int(n_syl))):
        accented = i == 0 or (i > 2 and v.random() < accent_p)
        ms = float(v.choice([45, 62, 78, 100, 140, 180], p=[.2, .2, .15, .2, .15, .1]))
        if accented:
            kw = dict(lo=(float(v.choice([1195, 1240])), float(v.choice([945, 1000]))),
                      hi=(float(v.choice([4250, 4450])), 3750.0), amp=1.0, accent=True, mix=0.8)
            ms = max(ms, 110.0)
        elif v.random() < 0.14:        # growly syllable: slow deep flutter, high whistle falling
            kw = dict(lo=(840.0, 835.0), hi=(4050.0, 3200.0), fm=75.0, idx_hi=5.0, mix=1.1,
                      amp=v.uniform(0.5, 0.7))
            ms = max(ms, 140.0)
        else:
            low = float(v.choice([840, 840, 840, 990, 1000]))
            centre = v.uniform(3650.0, 4150.0)
            kw = dict(lo=(low * v.uniform(0.995, 1.012), low), hi=(centre, centre - v.uniform(0.0, 200.0)),
                      fm=v.uniform(142.0, 158.0), mix=v.uniform(0.4, 0.8), amp=v.uniform(0.4, 0.85))
        kw["lo"] = tuple(f * base for f in kw["lo"])
        gap = float(v.choice([15, 30, 50, 50, 55, 85]))
        # the syllable is a little longer than its slot: its tail leans into the gap
        lean = min(gap * 0.7, 30.0)
        marks.append((line.pos, kw["lo"][1]))
        line.add(chat_syl(v, (ms + lean) / tempo, lean=lean / tempo, **kw), advance_ms=ms / tempo)
        marks.append((line.pos, kw["lo"][1]))
        line.rest(gap / tempo)
    y = line.out()
    # the hum: the low whistle carried on, quietly, through the whole run
    N = len(y)
    pos, hz = zip(*marks)
    f = np.exp(np.interp(np.arange(N), pos, np.log(hz)))
    k = n(18)
    c = np.cumsum(np.pad(f, (k + 1, k), mode="edge"))          # moving average: no sudden pitch steps
    f = (c[2 * k + 1:] - c[:-(2 * k + 1)]) / (2 * k + 1)
    hum = np.sin(osc(f * drift(v, N))) * breathe(v, N, 0.35, 7.0) * env(N, 30.0, 60.0)
    return y + 0.09 * min(v.legato, 2.0) * hum


# ---- glides: near-pure sliding tones ----------------------------------------
def glide_run(v, n_syl=6, tempo=1.0):
    """A run of short notes climbing from about 900 Hz to about 2.8 kHz; the
    last one droops. The classic rising 'beep-beep-bip-BEEP'."""
    n_syl = max(2, int(n_syl))
    start, top = 920.0 * _jit(v, 5), 2850.0 * _jit(v, 5)
    line = Line()
    for i in range(n_syl):
        last = i == n_syl - 1
        edge = i == 0 or i >= n_syl - 2
        if last:
            f0 = top * 0.975
            pts = [(0.0, f0), (0.45, f0 * 0.99), (1.0, f0 * v.uniform(0.78, 0.84))]
            ms, amp, rel = v.uniform(85, 110), 0.9, 45.0
        else:
            f0 = start * (top / start) ** (i / max(n_syl - 2.0, 1.0)) * _jit(v, 2)
            if i < n_syl - 2 and v.random() < 0.45:      # scoop up at the end
                pts = [(0.0, f0), (0.55, f0 * 1.01), (1.0, f0 * v.uniform(1.12, 1.3))]
            else:
                pts = [(0.0, f0), (1.0, f0 * v.uniform(0.985, 1.01))]
            ms = v.uniform(60, 115) if edge else float(v.choice([25, 45, 60, 70]))
            amp, rel = (1.0 if edge else v.uniform(0.2, 0.7)), 20.0
        gap = v.uniform(16, 48)
        ms, gap = ms / tempo, gap / tempo
        ring = min(gap * 0.8, 30.0)
        line.add(tone(v, pts, ms, amp, r=rel, drive=0.9, ring=ring) + _under(v, pts, ms, amp, 0.5, r=rel, ring=ring),
                 advance_ms=ms)
        line.rest(gap)
    return line.out()


def glide_word(v, low=610.0, peak=1500.0, end=700.0, ms=640.0):
    """One long arched note: up quickly, then a slow fall. Reads as a 'word'."""
    j = _jit(v, 5)
    pts = [(0.0, low * j), (v.uniform(0.18, 0.26), peak * j * _jit(v, 4)),
           (0.45, peak * j * 0.67), (1.0, end * j)]
    ms = ms * _jit(v, 12)
    return tone(v, pts, ms, 1.0, h=(1.0, 0.1, 0.04), a=14.0, r=80.0, drive=1.2) + _under(v, pts, ms, 1.0, 0.45, r=80.0)


def glide_question(v):
    """A low hum followed by a short note that rises and stays up: 'hm? ...eh?'"""
    j = _jit(v, 5)
    hum = tone(v, [(0.0, 360 * j), (0.5, 380 * j), (1.0, 430 * j)], 330 * _jit(v, 10), 1.0,
               h=(1.0, 0.7, 0.35, 0.15), a=16.0, r=40.0, drive=1.0, ring=50.0)
    ask_pts, ask_ms = [(0.0, 1030 * j), (0.45, 1550 * j), (1.0, 1520 * j)], 160 * _jit(v, 10)
    ask = tone(v, ask_pts, ask_ms, 0.5, drive=0.9) + _under(v, ask_pts, ask_ms, 0.5, 0.5)
    return Line().add(hum, advance_ms=len(hum) * 1000.0 / SR - 50.0).rest(v.uniform(45, 70)).add(ask).out()


# ---- boop-bip: the beatbox --------------------------------------------------
def boop(v, amp=1.0):
    """Low rising 'boop' - the kick drum of the voice. A swell, not a block:
    it buzzes a little and grows overtones at its loudest point."""
    j = _jit(v, 2)
    N = n(88) + n(45)
    u = np.linspace(0.0, 1.0, N)
    f = np.exp(np.interp(u, [0.0, 0.66, 1.0], np.log([455 * j, 720 * j, 735 * j]))) * drift(v, N)
    ph = osc(f)
    buzz = v.uniform(85.0, 110.0)                 # a neighbour tone this far above makes it purr
    y = (np.sin(ph) + 0.22 * np.sin(2.0 * ph) * breathe(v, N, 0.3) + 0.11 * np.sin(0.5 * ph)   # + an octave below, for body
         + 0.3 * min(v.grit, 1.5) * np.sin(osc(f + buzz)) * breathe(v, N, 0.3))
    hump = np.interp(u, [0.0, 0.3, 0.62, 1.0], [0.55, 1.0, 0.5, 0.0]) ** 1.2
    y = y * env(N, 18.0, 40.0, hump) * breathe(v, N, 0.15) * ring_over(v, N, n(45))
    y = y / max(np.abs(y).max(), 1e-9)
    return amp * saturate(y, 1.9 * v.grit, bias=0.25)


def bip(v, amp=0.42):
    """Quiet high answer: one falling breath with two softer parallel partials."""
    N = n(85) + n(25)
    u = np.linspace(0.0, 1.0, N)
    j = _jit(v, 2)
    f = np.exp(np.interp(u, [0.0, 0.2, 0.55, 0.8, 1.0], np.log([4500.0, 4300.0, 3100.0, 2550.0, 2500.0]))) * j
    f = f * (1.0 + 0.02 * np.sign(np.sin(2.0 * np.pi * 55.0 * np.arange(N) / SR)))   # faint step ripple
    f = f * drift(v, N)
    y = (np.sin(osc(f)) * breathe(v, N, 0.25) + 0.45 * np.sin(osc(f * 0.79)) * breathe(v, N, 0.4)
         + 0.2 * np.sin(osc(f * 0.61)) * breathe(v, N, 0.5))
    y = y / 1.65 * env(N, 7.0, 70.0, (1.0 - 0.6 * u) * punch(v, N, 0.3, 15.0)) * ring_over(v, N, n(25))
    return amp * saturate(y / max(np.abs(y).max(), 1e-9), 0.7 * v.grit)


def boopbip(v, reps=4, period=332.0):
    """`reps` boop-bip pairs, one per `period` ms, the bip on the off-beat."""
    half = period / 2.0
    line = Line()
    for _ in range(max(1, int(reps))):
        b, p = boop(v, v.uniform(0.85, 1.0)), bip(v, 0.42 * v.uniform(0.75, 1.1))
        swing = v.uniform(-6.0, 6.0)            # the off-beat is never exactly on the grid
        line.add(b, advance_ms=half + swing).add(p, advance_ms=half - swing)
    return line.out()[:line.pos]


# ---- chirp: a rising whip, then a low thump ---------------------------------
def chirp(v, lo=1750.0, hi=3700.0, ms=115.0, amp=0.7):
    """Fast upward whip. Mostly a smooth glide with a faint stepped ripple
    (hard steps sound like a computer error). It snaps on and fades, and a
    slightly late shadow of itself makes it shimmer."""
    lo, hi = lo * _jit(v, 4), hi * _jit(v, 5)
    N = n(ms * _jit(v, 10))
    lag = n(v.uniform(11.0, 17.0))
    u = np.linspace(0.0, 1.0, N)
    lf = np.log(lo) + (np.log(hi) - np.log(lo)) * u ** 0.8
    f = np.exp(0.65 * lf + 0.35 * np.round(lf * 9.0) / 9.0) * drift(v, N)
    ph = osc(f)
    y = np.sin(ph) + 0.16 * np.sin(osc(f * 1.5)) * breathe(v, N, 0.4) + 0.03 * np.sin(2.0 * ph)
    shape = np.interp(u, [0.0, 0.18, 0.55, 1.0], [0.6, 1.0, 0.55, 0.3]) * breathe(v, N, 0.2)
    y = y / 1.4 * env(N, 8.0, 30.0, shape)
    shadow = np.zeros(N + lag)
    shadow[:N] += y
    shadow[lag:] += 0.45 * min(v.grit, 1.6) * y
    shadow = shadow / max(np.abs(shadow).max(), 1e-9)
    out = amp * saturate(shadow, 0.35 * v.grit)
    # the low second voice underneath, and a little shimmer on top (as on the 'whee')
    ms_n = N * 1000.0 / SR
    low = _under(v, [(0.0, lo), (1.0, hi)], ms_n, amp, 0.45, r=30.0)
    shine = fm(v, [(0.0, 9100.0), (1.0, 9700.0)], ms_n, 150.0, 4.0, 0.12 * amp, ratio=False, a=8.0, r=30.0, drive=0.2,
               kick=0.0)
    M = min(N, len(low), len(shine))
    out[:M] += low[:M] + min(v.air, 2.0) * shine[:M] * shape[:M]
    return out


def thump(v, f=390.0, ms=60.0, amp=0.36):
    """The soft low note under a chirp; it hums on a little."""
    f = f * _jit(v, 3)
    return tone(v, [(0.0, f * 1.04), (1.0, f)], ms, amp, h=(1.0, 0.08), a=8.0, r=25.0, drive=0.9,
                ring=70.0, kick=0.2)


def chirp_thump(v, ms=115.0):
    """One chirp with its thump; the thump starts while the chirp is still fading."""
    c = chirp(v, ms=ms)
    gap = v.uniform(10, 30)
    return Line().add(c, advance_ms=len(c) * 1000.0 / SR + gap - 22.0).add(thump(v)).out()


def chirps(v, reps=4, gap=200.0):
    """`reps` chirp-and-thump pairs."""
    line = Line()
    for _ in range(max(1, int(reps))):
        pair = chirp_thump(v)
        line.add(pair, advance_ms=len(pair) * 1000.0 / SR - 70.0 + gap * _jit(v, 15))
    return line.out()


# ---- bell: a held ringing tone ----------------------------------------------
# (ratio to the fundamental, level, how much its loudness wanders)
# The upper ones are kept low: measured against the reference bell, louder ones sting.
_BELL_PARTIALS = ((1.0, 1.0, 0.25), (1.41, 0.26, 0.7), (2.26, 0.17, 0.75), (2.62, 0.2, 0.75),
                  (3.03, 0.09, 0.8), (3.52, 0.035, 0.8), (4.4, 0.012, 0.8), (5.05, 0.006, 0.8))


def bell(v, f=2075.0, ms=350.0, amp=1.0, bend=0.0):
    """Ringing tone with inharmonic overtones. Each overtone lives its own life:
    it comes in at its own moment, wavers at its own rate and may fade out and
    return. `bend` arches the pitch (used for grace notes)."""
    N = n(ms)
    t = np.arange(N) / SR
    u = np.linspace(0.0, 1.0, N)
    arch = 1.0 + bend * np.sin(np.pi * u)
    common = drift(v, N)
    y = np.zeros(N)
    for i, (ratio, level, roam) in enumerate(_BELL_PARTIALS):
        late = v.uniform(0.0, 0.12) if i else 0.0                 # overtones arrive a touch late
        early = v.uniform(0.75, 1.0) if i else 1.0                # ... and may leave early
        own = np.clip((u - late) / 0.06, 0.0, 1.0) * np.clip((early - u) / 0.15, 0.0, 1.0)
        own = 1.0 + min(v.life, 1.0) * (own - 1.0)
        fp = f * ratio * arch * common * drift(v, N, 9.0, 20.0)
        y += level * np.sin(osc(fp) + v.uniform(0.0, 6.28)) * breathe(v, N, roam, 22.0) * own
    e = env(N, 16.0, 45.0, punch(v, N, 0.35, 35.0) * (0.92 + 0.08 * np.sin(2.0 * np.pi * 3.3 * t)))
    y = y * e
    out = amp * saturate(y / max(np.abs(y).max(), 1e-9), 0.6 * v.grit)
    low = _under(v, [(0.0, f), (1.0, f)], ms, amp, 0.45, r=45.0)
    M = min(N, len(low))
    out[:M] += low[:M]
    return out


def bell_call(v, calls=2):
    """Grace note, then a held bell tone - `calls` times. A greeting."""
    j = _jit(v, 1.5)
    line = Line()
    for i in range(max(1, int(calls))):
        line.add(bell(v, 2290 * j, v.uniform(62, 74), 0.6 + 0.1 * i, bend=v.uniform(0.045, 0.06)))
        line.rest(v.uniform(90, 110))
        line.add(bell(v, 2075 * j, v.uniform(335, 365), 0.9 + 0.1 * i))
        line.rest(v.uniform(100, 125))
    return line.out()


# ---- sweep: one long upward slide -------------------------------------------
def sweep(v, ms=400.0):
    """Slides up to about 2.1 kHz and settles back, getting quieter as it rises
    (anything louder or higher hurts on a small speaker)."""
    j = _jit(v, 4)
    pts = [(0.0, 700 * j), (0.3, 1050 * j), (0.62, 1750 * j), (0.74, 2100 * j), (0.84, 2050 * j), (1.0, 1600 * j)]
    y = tone(v, pts, ms, 1.0, h=(1.0, 0.06), a=12.0, r=60.0, drive=1.3) + _under(v, pts, ms, 1.0, 0.45, r=60.0)
    return y * np.interp(np.linspace(0.0, 1.0, len(y)), [0.0, 0.5, 0.75, 1.0], [1.0, 0.9, 0.6, 0.55])


# ---- tune: the whistled signature phrase -------------------------------------
def tune(v, tempo=1.0, lead=None, tail=None):
    """A whistled little phrase: a few short notes on one pitch, a quick slide up,
    then a louder note that falls back - 'di-di-di wheeEE-oh'. `lead` picks the
    opening notes ('high' around 2 kHz or 'low' around 1.45 kHz), `tail` whether
    two pairs of small notes follow; both are left to chance when None."""
    j = _jit(v, 3)
    lead = lead or ("high" if v.random() < 0.6 else "low")
    tail = (v.random() < 0.5) if tail is None else tail
    line = Line()

    def note(pts, ms, amp, gap, r=18.0):
        ms, gap = ms / tempo, gap / tempo
        pts = [(u, f * j) for u, f in pts]
        ring = min(gap * 0.8, 28.0)
        y = tone(v, pts, ms, amp, h=(1.0, 0.07, 0.02), a=6.0, r=r, drive=0.8, ring=ring)
        line.add(y + _under(v, pts, ms, amp, r=r, ring=ring), advance_ms=ms)
        line.rest(gap)

    if lead == "high":
        for _ in range(int(v.integers(2, 4))):                   # di-di-di
            note([(0.0, 1975), (1.0, 1965)], v.uniform(36, 48), v.uniform(0.45, 0.7), v.uniform(38, 50))
        for _ in range(int(v.integers(1, 3))):                   # two that scoop upward
            note([(0.0, 1800), (0.5, 1940), (1.0, 2115)], v.uniform(55, 70), v.uniform(0.45, 0.65), v.uniform(36, 48))
    else:
        for _ in range(2):
            note([(0.0, 1425), (1.0, 1520)], v.uniform(42, 55), v.uniform(0.6, 0.8), v.uniform(30, 42))
        for _ in range(2):
            note([(0.0, 2140), (1.0, 2010)], v.uniform(50, 65), v.uniform(0.45, 0.65), v.uniform(36, 48))
    line.rest(v.uniform(25, 50) / tempo)
    note([(0.0, 1340), (0.3, 1470), (0.55, 1740), (0.8, 2350), (1.0, 2510)], v.uniform(120, 140), 0.8,
         v.uniform(75, 100), r=25.0)                             # the slide up
    note([(0.0, 2690), (0.25, 2670), (0.6, 2360), (1.0, 2195)], v.uniform(88, 104), 1.0,
         v.uniform(110, 150), r=30.0)                            # ... and the fall back
    if tail:
        note([(0.0, 1410), (1.0, 1470)], v.uniform(36, 46), 0.5, v.uniform(34, 44))
        note([(0.0, 1405), (1.0, 1555)], v.uniform(46, 56), 0.6, v.uniform(34, 44))
        note([(0.0, 2165), (1.0, 2050)], v.uniform(44, 54), 0.6, v.uniform(44, 56))
        note([(0.0, 2130), (1.0, 2040)], v.uniform(36, 46), 0.7, 0.0)
    return line.out()


# ---- arch: a quick 'whee' over a low hum --------------------------------------
def _tremble(v, N, rate, depth, fade_ms=None):
    """Loudness factor that shivers `rate` times a second; with `fade_ms` the
    shiver dies away after that long."""
    t = np.arange(N) / SR
    d = depth * min(v.grit, 1.5)
    if fade_ms:
        d = d * np.exp(-t / (fade_ms / 1000.0))
    return 1.0 - d * (0.5 - 0.5 * np.cos(2.0 * np.pi * rate * t + v.uniform(0.0, 6.28)))


def arch(v, big=True, hum=True, amp=1.0, tail=None):
    """A whistle that shoots up and comes straight back down - 'whee'. The big
    one reaches 3.1 kHz, the small one 2.3 kHz and lingers at the top. The low
    second voice sits underneath (`hum`; the body knob sets how loud), and on the
    way down a short buzzing block may join in (`tail`; left to chance when None)."""
    j = _jit(v, 4)
    if big:
        pts = [(0.0, 1230), (0.2, 1560), (0.48, 3110), (0.55, 3000), (0.9, 1620), (1.0, 1600)]
        ms = 250.0 * _jit(v, 8)
    else:
        pts = [(0.0, 1330), (0.4, 2200), (0.58, 2270), (0.74, 2230), (1.0, 1550)]
        ms = 235.0 * _jit(v, 8)
    y = tone(v, [(u, f * j) for u, f in pts], ms, amp, h=(1.0, 0.02), a=14.0, r=45.0, drive=0.5)
    # the top is the quiet part: loud highs sting
    u = np.linspace(0.0, 1.0, len(y))
    y = y * np.interp(u, [0.0, 0.3, 0.5, 0.75, 1.0], [0.8, 1.0, 0.6, 1.0, 0.7])
    shine = fm(v, [(0.0, 9100.0 * j), (1.0, 9700.0 * j)], ms, 150.0, 4.0, 0.2 * amp, ratio=False, a=14.0, r=45.0,
               drive=0.2, kick=0.0)
    y = y + min(v.air, 2.0) * shine * np.interp(u, [0.0, 0.3, 0.5, 0.75, 1.0], [0.8, 1.0, 0.6, 1.0, 0.7])
    k = _jit(v, 4)
    low = tone(v, [(0.0, 205 * k), (0.2, 335 * k), (0.45, 370 * k), (0.62, 290 * k), (0.75, 420 * k), (1.0, 495 * k)],
               ms + 25.0, 0.7 * amp, h=(1.0, 0.05), a=20.0, r=50.0, drive=0.6, kick=0.2)
    low = low * _tremble(v, len(low), v.uniform(70.0, 90.0), 0.5, fade_ms=110.0)
    block = _burr_block(v, 110.0 * _jit(v, 10), 0.5 * amp, centre=2240.0 * k)
    with_tail = (v.random() < 0.45) if tail is None else tail
    line = Line()
    if hum:
        line.add(min(v.body, 2.0) * low, advance_ms=12.0)
    line.add(y, advance_ms=ms * 0.58)
    if with_tail and big:
        line.add(block)
    return line.out()


# ---- hoot and ping: the low voice ---------------------------------------------
def hoot(v, amp=1.0):
    """One short, low, round 'hoo' that rises and falls (300 - 450 - 335 Hz).
    Now and then it shivers."""
    j = _jit(v, 4)
    pts = [(0.0, 300 * j), (0.3, 395 * j), (0.5, 448 * j), (0.62, 440 * j), (0.85, 370 * j), (1.0, 335 * j)]
    y = tone(v, pts, 175.0 * _jit(v, 10), amp, h=(1.0, 0.06), a=16.0, r=40.0, drive=0.6, kick=0.2)
    rate, shiver = v.uniform(34.0, 66.0), v.random() < 0.4
    return y * _tremble(v, len(y), rate, 0.6) if shiver else y


def ping(v, amp=1.0, shiver=None):
    """A soft low note that slides up (355 to 700 Hz) while it dies away - a
    sonar 'pwooip'. `shiver` makes it tremble (left to chance when None)."""
    j = _jit(v, 3)
    pts = [(0.0, 355 * j), (0.15, 400 * j), (0.5, 520 * j), (0.8, 630 * j), (1.0, 700 * j)]
    y = tone(v, pts, 275.0 * _jit(v, 6), amp, h=(1.0, 0.03), a=14.0, r=60.0, drive=0.45, kick=0.3)
    u = np.linspace(0.0, 1.0, len(y))
    y = y * np.interp(u, [0.0, 0.12, 0.4, 0.7, 1.0], [0.8, 1.0, 0.55, 0.2, 0.05])
    rate = v.uniform(18.0, 47.0)
    shiver = (v.random() < 0.35) if shiver is None else shiver
    return y * _tremble(v, len(y), rate, 0.75) if shiver else y


def pings(v, reps=4, period=900.0):
    """`reps` pings, one every `period` ms - searching, scanning."""
    line = Line()
    reps = max(1, int(reps))
    for i in range(reps):
        p = ping(v, v.uniform(0.85, 1.0), shiver=None if i < reps - 1 else True)
        line.add(p, advance_ms=period * _jit(v, 4))
    return line.out()[:line.pos - n(period * 0.45)]


# ---- gallop: boops going up and down, twice as fast as the beatbox -------------
def gallop(v, reps=6, period=165.0):
    """`reps` low notes, alternately sliding up (425 to 615 Hz) and down (520 to
    335 Hz), one every `period` ms, with a faint high whip after each down one."""
    line = Line()
    for i in range(max(2, int(reps))):
        j = _jit(v, 2)
        if i % 2 == 0:
            pts = [(0.0, 425 * j), (0.3, 485 * j), (0.6, 560 * j), (1.0, 615 * j)]
        else:
            pts = [(0.0, 520 * j), (0.3, 480 * j), (0.65, 395 * j), (1.0, 335 * j)]
        b = tone(v, pts, 82.0, v.uniform(0.85, 1.0), h=(1.0, 0.06), a=10.0, r=30.0, drive=0.8, ring=30.0)
        start = line.pos
        line.add(b, advance_ms=period + v.uniform(-5.0, 5.0))
        if i % 2 == 1:
            end = line.pos
            line.pos = start + n(45.0)
            line.add(bip(v, 0.12 * v.uniform(0.7, 1.1)))
            line.pos = end
    return line.out()


# ---- buzz: the rough, talking voice -------------------------------------------
def _buzz(v, ms, f0, formants, amp=1.0, glide=1.0, a=10.0, r=25.0, rough=0.0):
    """A buzzing note: a string of clicks `f0` times a second, coloured by
    `formants` [(centre Hz, width Hz, level), ...] like a mouth colours a voice."""
    N = n(ms)
    f = f0 * np.linspace(1.0, glide, N) * drift(v, N, 12.0)
    ph = osc(f)
    y = np.zeros(N)
    for k in range(1, int(5200.0 / f0) + 1):
        fk = k * f0
        w = 0.004 + sum(g * np.exp(-0.5 * ((fk - c) / b) ** 2) for c, b, g in formants)
        if w > 0.008:
            y += w * np.cos(k * ph)
    shine = np.zeros(N)                           # the shimmer: a few of the click train's overtones far up
    for k in range(int(8500.0 / f0), int(9700.0 / f0) + 1):
        shine += np.cos(k * ph)
    y = y + min(v.air, 2.0) * 0.05 * shine
    if rough:                                     # every second click weaker: a rattle an octave down
        y = y * (1.0 - rough * min(v.grit, 1.5) * (0.5 - 0.5 * np.cos(0.5 * ph)))
    y = y * env(N, a, r, punch(v, N, 0.3) * breathe(v, N, 0.3, 14.0))
    return amp * saturate(y / max(np.abs(y).max(), 1e-9), 0.9 * v.grit, bias=0.15)


def purr(v):
    """A short rough 'brt' and a longer 'brrrr' - a grumble, a raspberry."""
    f0 = 139.0 * _jit(v, 3)
    a = _buzz(v, v.uniform(95, 125), f0, [(415, 80, 0.9), (1270, 150, 0.7), (3730, 220, 0.5)], 0.75, rough=0.4)
    b = _buzz(v, v.uniform(220, 290), f0 * v.uniform(0.99, 1.02),
              [(833, 90, 0.8), (1460, 130, 1.0), (3050, 300, 0.1)], 1.0, glide=v.uniform(0.98, 1.0), rough=0.6)
    return Line().add(a).rest(v.uniform(30, 55)).add(b).out()


def babble(v, n_syl=6, tempo=1.0):
    """`n_syl` buzzing syllables with a bright edge around 3.7 kHz - the voice
    'talking' in its rough register."""
    f0 = 148.0 * _jit(v, 4)
    line = Line()
    for i in range(max(1, int(n_syl))):
        edge = v.uniform(3450.0, 3900.0)
        mouth = v.uniform(800.0, 900.0)
        long_one = i == 0 or v.random() < 0.2
        ms = (v.uniform(130, 200) if long_one else v.uniform(35, 80)) / tempo
        y = _buzz(v, ms, f0 * _jit(v, 3), [(mouth, 160, 1.0), (mouth * 1.55, 200, 0.75), (edge, 380, 0.6)],
                  v.uniform(0.6, 1.0), glide=v.uniform(0.97, 1.03), a=8.0, r=22.0, rough=0.3)
        line.add(y).rest(v.uniform(35, 70) / tempo)
    return line.out()


# ---- stairs: three notes climbing ----------------------------------------------
def stairs(v, tempo=1.0):
    """Three soft, slowly rising notes, each starting higher than the last and
    each carrying its octave - something powering up, a result coming in."""
    j = _jit(v, 3)
    line = Line()
    steps = (((930, 1060), (0.55, 1.0)), ((1280, 1480), (1.0, 0.45)), ((1615, 1760), (1.0, 0.3)))
    for i, ((lo, hi), h) in enumerate(steps):
        ms = v.uniform(235, 275) / tempo
        y = tone(v, [(0.0, lo * j), (1.0, hi * j)], ms, 0.7 + 0.15 * i, h=h, a=45.0, r=70.0, drive=0.35,
                 ring=40.0, kick=0.0)
        y = y + _under(v, [(0.0, lo * j), (1.0, hi * j)], ms, 0.7 + 0.15 * i, 0.4, r=70.0, ring=40.0)
        line.add(y, advance_ms=ms)
        line.rest(v.uniform(55, 85) / tempo)
    return line.out()


# ---- scanner: the hum of the scanning lamp --------------------------------------
# (Hz, level) of the tones the hum is made of. All of them buzz 70 times a second.
_SCAN_TONES = ((1485, 0.11), (1550, 0.25), (1655, 0.2), (1792, 0.14), (2083, 0.25), (2137, 0.45), (2247, 0.5),
               (2387, 0.12), (2605, 0.11), (2968, 0.06), (3380, 0.4), (3450, 0.5), (3614, 0.5), (3773, 1.0),
               (4007, 0.5), (4077, 0.63), (4236, 0.55), (4414, 1.0), (4804, 0.11), (5106, 0.11), (5838, 0.12),
               (6166, 0.22), (6462, 0.07), (6936, 0.1), (7119, 0.06))
_SCAN_BUZZ_HZ, _SCAN_BLIP_HZ, _SCAN_BLIP_EVERY = 70.0, 5250.0, 0.455


def scanner(v, seconds=3.6, loop=False):
    """The steady, shimmering hum of the scanner lamp: a stack of high tones
    that all buzz at 70 Hz, a slow swell, and a small 5.25 kHz blip a little more
    than twice a second. With `loop=True` the end runs seamlessly into the start,
    so the result can be played in a loop for as long as the lamp is on."""
    seconds = min(60.0, max(1.0, float(seconds)))
    N = int(SR * seconds)
    X = n(400.0) if loop else 0                       # extra length that is folded back for the loop
    M = N + X
    t = np.arange(M) / SR
    grit = min(v.grit, 2.0)
    buzz_f = _SCAN_BUZZ_HZ * drift(v, M, 25.0, 6.0)
    bph = osc(buzz_f)
    y = np.zeros(M)
    for f, level in _SCAN_TONES:
        idx = v.tex.uniform(0.5, 1.1) * (0.4 + 0.6 * grit)        # how wide the buzz smears this tone
        own = breathe(v, M, 0.6, 7.0)                             # every tone flickers on its own
        y += level * np.sin(osc(f * drift(v, M, 8.0, 5.0)) + v.tex.uniform(0.0, 6.28)
                            + idx * np.sin(bph + v.tex.uniform(0.0, 6.28))) * own
    pulse = (0.5 + 0.5 * np.cos(bph)) ** 2
    y = y * (1.0 - 0.6 * min(grit, 1.5) / 1.5 * 1.5 * (1.0 - pulse) * 0.667)
    # a faint hiss fills the gaps between the tones
    hiss = np.fft.rfft(v.tex.normal(0.0, 1.0, M))
    fr = np.fft.rfftfreq(M, 1.0 / SR)
    hiss *= np.exp(-0.5 * ((fr - 3900.0) / 1500.0) ** 2)
    hiss = np.fft.irfft(hiss, M)
    y = y / np.sqrt((y ** 2).mean()) + 0.4 * hiss / np.sqrt((hiss ** 2).mean()) * (0.4 + 0.6 * pulse)
    y = y * np.clip(1.0 + min(v.life, 2.0) * (0.22 * np.sin(2.0 * np.pi * t / v.uniform(1.25, 1.6) + v.uniform(0.0, 6.28))
                                              + wander(v, M, 2.5, 0.2)), 0.3, 1.8)
    # the blips
    level = np.sqrt((y ** 2).mean())
    at = v.uniform(0.05, 0.3)
    while at < M / SR - 0.1:
        B = n(v.uniform(85.0, 110.0))
        i0 = int(at * SR)
        tb = np.arange(B) / SR
        b = np.sin(2.0 * np.pi * _SCAN_BLIP_HZ * tb) * (1.0 - 0.5 * (0.5 - 0.5 * np.cos(2.0 * np.pi * 48.0 * tb)))
        b = b * np.sin(np.pi * np.arange(B) / B) ** 1.5
        y[i0:i0 + B] += 2.3 * level * v.uniform(0.7, 1.0) * b[:max(0, M - i0)]
        at += _SCAN_BLIP_EVERY * _jit(v, 5)
    # keep it inside the band the lamp sound lives in (0.9 - 8 kHz)
    Y = np.fft.rfft(y)
    Y *= 1.0 / (1.0 + (950.0 / np.maximum(fr, 1.0)) ** 12) / (1.0 + (fr / 7900.0) ** 24)
    y = np.fft.irfft(Y, M)
    if loop:
        w = np.sin(0.5 * np.pi * np.arange(X) / X)
        y[:X] = y[:X] * w + y[N:] * np.sqrt(1.0 - w ** 2)
        y = y[:N]
    else:
        y = y * env(N, 60.0, 120.0)
    return y / max(np.abs(y).max(), 1e-9)


# ---- burr: a flat, buzzing block of sound ---------------------------------------
def _burr_block(v, ms, amp=1.0, centre=2140.0):
    """The block itself: one tone around 2.1 kHz shaken 137-159 times a second so
    hard that it spreads into an even band from about 1.2 to 3.1 kHz. It switches
    on and off sharply."""
    return fm(v, [(0.0, centre), (1.0, centre)], ms, v.uniform(137.0, 159.0), 6.0, amp, ratio=False,
              a=4.0, r=9.0, drive=0.3, kick=0.1, air=(centre * 4.25, 6.0, 0.36))


def burr(v, ms=None, amp=1.0):
    """One buzzing block ('brrt') with the low voice sliding up underneath."""
    ms = v.uniform(90.0, 135.0) if ms is None else ms
    j = _jit(v, 4)
    low = tone(v, [(0.0, 380 * j), (1.0, 470 * j)], ms + 15.0, 0.6 * amp, h=(1.0, 0.05), a=8.0, r=20.0, drive=0.5,
               kick=0.2)
    return Line().add(min(v.body, 2.0) * low, advance_ms=0.0).add(_burr_block(v, ms, amp, 2140.0 * j)).out()


def burrs(v, reps=4, period=200.0):
    """A cheer: a short bright note, then a buzzing block - `reps` times, with the
    low voice climbing under each pair. 'pi-BRRT pi-BRRT'."""
    line = Line()
    for _ in range(max(1, int(reps))):
        j = _jit(v, 3)
        start = line.pos
        low = tone(v, [(0.0, 330 * j), (0.5, 380 * j), (1.0, 450 * j)], period * 0.95, 0.6, h=(1.0, 0.05),
                   a=10.0, r=25.0, drive=0.5, kick=0.2)
        line.add(min(v.body, 2.0) * low, advance_ms=0.0)
        line.pos = start + n(v.uniform(18.0, 30.0))
        line.add(fm(v, [(0.0, 2960 * j), (1.0, 3000 * j)], v.uniform(55.0, 70.0), 0.105, 0.5, 0.45, a=6.0, r=14.0,
                    air=(9300.0 * j, 1.5, 0.7)))
        line.add(_burr_block(v, v.uniform(85.0, 110.0), 1.0, 2140.0 * j))
        line.pos = start + n(period * _jit(v, 4))
    return line.out()


# ---- sing, moan, wow: the rich voice ---------------------------------------------
def sing(v, f0=1035.0, ms=700.0, amp=1.0, fall=1.0, ratio=0.4, index=2.0):
    """A held, rich 'aah': a note with a second tone at four tenths of its pitch
    woven in, which gives a hollow, vowel-like colour. `fall` lets it sink."""
    j = _jit(v, 3)
    pts = [(0.0, f0 * j * 1.03), (0.08, f0 * j), (0.6, f0 * j * (1.0 + fall) / 2.0 * v.uniform(0.99, 1.01)), (1.0, f0 * j * fall)]
    return fm(v, pts, ms, ratio, index, amp, a=14.0, r=60.0, drive=0.5)


def sing_call(v):
    """A short 'ah', a breath, then a long held 'aaah'."""
    j = _jit(v, 3)
    first = sing(v, 1130.0 * j, v.uniform(130, 170), 0.85, fall=0.96)
    return Line().add(first).rest(v.uniform(160, 210)).add(sing(v, 1035.0 * j, v.uniform(620, 760))).out()


def moan(v):
    """A sinking, worried 'oooh' (970 down to about 400 Hz) and a small low hum
    after it."""
    j = _jit(v, 4)
    fall = fm(v, [(0.0, 975 * j), (0.2, 830 * j), (0.4, 620 * j), (0.65, 465 * j), (1.0, 330 * j)],
              v.uniform(560, 660), 0.42, [(0.0, 1.0), (0.3, 0.5), (1.0, 0.15)], 1.0, a=16.0, r=90.0, drive=0.3,
              shape=[(0.0, 0.8), (0.4, 1.0), (1.0, 0.45)])
    hum = tone(v, [(0.0, 345 * j), (0.25, 420 * j), (0.6, 420 * j), (1.0, 330 * j)], v.uniform(300, 380), 0.55,
               h=(1.0, 0.05), a=30.0, r=90.0, drive=0.3, kick=0.1)
    return Line().add(fall).rest(v.uniform(150, 240)).add(hum).out()


def wow(v, ms=1400.0):
    """One long, amazed 'woooOOOooow': a deep note that climbs two octaves and
    comes back, with a bright overtone riding high above it."""
    j = _jit(v, 4)
    pos = np.linspace(0.0, 1.0, 41)                 # a smooth hill: 40 Hz at the ends, 805 Hz at the top
    pts = list(zip(pos, 805.0 * j * np.exp(-3.0 * ((pos - 0.46) / 0.5) ** 2)))
    y = tone(v, pts, ms * _jit(v, 8), 1.0, h=(0.55, 0.15, 0.15, 0.15, 0.15, 0.15, 0.2, 0.6, 0.06, 0.04, 0.03),
             a=120.0, r=200.0, drive=0.3, kick=0.0)
    u = np.linspace(0.0, 1.0, len(y))
    return y * np.interp(u, [0.0, 0.2, 0.46, 0.8, 1.0], [0.2, 0.6, 1.0, 0.55, 0.15])


# ---- swoop, pew, tumble, zips: fast figures ---------------------------------------
def swoop(v, reps=2, period=365.0):
    """A whistle that shoots right up out of hearing and drops back in
    ('wheeep'), `reps` times. The top is kept quiet."""
    line = Line()
    for _ in range(max(1, int(reps))):
        j = _jit(v, 4)
        start = line.pos
        up = tone(v, [(0.0, 2640 * j), (0.12, 3660 * j), (0.4, 5500 * j), (0.7, 7800 * j), (1.0, 9900 * j)],
                  95.0, 0.6, h=(1.0, 0.0), a=6.0, r=18.0, drive=0.3)
        up = up * np.interp(np.linspace(0.0, 1.0, len(up)), [0.0, 0.3, 1.0], [1.0, 0.7, 0.22])
        low_up = tone(v, [(0.0, 445 * j), (1.0, 660 * j)], 95.0, 0.6, h=(1.0, 0.05), a=8.0, r=20.0, drive=0.5, kick=0.2)
        down = tone(v, [(0.0, 6700 * j), (0.25, 4550 * j), (0.5, 3200 * j), (0.72, 2400 * j), (1.0, 2370 * j)],
                    115.0, 0.6, h=(1.0, 0.0), a=8.0, r=30.0, drive=0.3)
        down = down * np.interp(np.linspace(0.0, 1.0, len(down)), [0.0, 0.4, 1.0], [0.35, 0.9, 1.0])
        low_down = tone(v, [(0.0, 600 * j), (0.5, 410 * j), (1.0, 215 * j)], 85.0, 0.6, h=(1.0, 0.05), a=8.0, r=25.0,
                        drive=0.5, kick=0.2)
        body = min(v.body, 2.0)
        line.add(body * low_up, advance_ms=0.0).add(up)
        line.pos = start + n(180.0)
        line.add(body * low_down, advance_ms=0.0).add(down)
        line.pos = start + n(period * _jit(v, 4))
    return line.out()


def pew(v, n_stutter=None):
    """A bored 'peeeeew': a high note that jumps on and slowly sinks and fades,
    drops away, and ends in a stutter of small notes - 'di-di-di-di-di'."""
    j = _jit(v, 3)
    hold = fm(v, [(0.0, 1560 * j), (0.05, 2495 * j), (0.5, 2260 * j), (1.0, 2050 * j)], v.uniform(620, 720), 143.0,
              0.12, 1.0, ratio=False, a=6.0, r=80.0, drive=0.15, shape=[(0.0, 1.0), (0.6, 0.7), (1.0, 0.12)])
    # two faint side notes that sink faster than the main one give the note its depth
    hold_ms = len(hold) * 1000.0 / SR
    over = tone(v, [(0.0, 5000 * j), (0.3, 4000 * j), (1.0, 3000 * j)], hold_ms, 0.1, h=(1.0, 0.0), a=20.0, r=200.0,
                drive=0.2, kick=0.0)
    under = tone(v, [(0.0, 1000 * j), (0.3, 850 * j), (1.0, 750 * j)], hold_ms, 0.12, h=(1.0, 0.0), a=20.0, r=200.0,
                 drive=0.2, kick=0.0)
    m = min(len(hold), len(over), len(under))
    hold = hold[:m] + over[:m] + min(v.body, 2.0) * under[:m]
    drop_pts = [(0.0, 1820 * j), (0.25, 1570 * j), (0.5, 1400 * j), (0.75, 1345 * j), (1.0, 1410 * j)]
    drop = tone(v, drop_pts, 190.0, 0.8, h=(1.0, 0.05), a=8.0, r=20.0, drive=0.3, ring=20.0)
    line = Line().add(hold).rest(v.uniform(15, 35)).add(drop + _under(v, drop_pts, 190.0, 0.8, 0.5, ring=20.0),
                                                        advance_ms=190.0)
    line.rest(v.uniform(40, 60))
    count = int(v.integers(5, 9)) if n_stutter is None else max(1, int(n_stutter))
    for i in range(count):
        pts = [(0.0, 1470 * j), (1.0, 1385 * j)]
        ms, amp = v.uniform(40, 52), v.uniform(0.45, 0.8)
        y = tone(v, pts, ms, amp, h=(1.0, 0.06), a=5.0, r=14.0, drive=0.3, ring=18.0)
        line.add(y + _under(v, [(u, f * 0.76) for u, f in pts], ms, amp, 0.7, r=14.0, ring=18.0), advance_ms=ms)
        line.rest(v.uniform(28, 38))
    return line.out()


def tumble(v):
    """A worried note high up that then tumbles down a staircase of tiny steps."""
    j = _jit(v, 3)
    pre = tone(v, [(0.0, 1935 * j), (1.0, 1990 * j)], v.uniform(55, 75), 0.3, h=(1.0, 0.05), a=8.0, r=15.0, drive=0.5)
    top = fm(v, [(0.0, 3160 * j), (0.3, 3110 * j), (1.0, 3055 * j)], v.uniform(170, 210), 0.105, 1.0, 0.75,
             a=10.0, r=12.0, drive=0.4, ring=15.0)
    steps = int(v.integers(11, 15))
    hz = 2880.0 * j * (1075.0 / 2880.0) ** (np.arange(steps) / (steps - 1.0))
    hz = hz * (1.0 + v.uniform(-0.015, 0.015, steps))
    pos = np.repeat(np.arange(steps + 1) / float(steps), 2)[1:-1]
    stair = fm(v, list(zip(pos, np.repeat(hz, 2))), steps * v.uniform(26.0, 31.0), 0.105, 1.0, 0.8, a=5.0, r=40.0,
               drive=0.4, shape=[(0.0, 1.0), (0.5, 0.75), (1.0, 0.15)])
    return Line().add(pre).rest(v.uniform(60, 90)).add(top, advance_ms=len(top) * 1000.0 / SR - 15.0).add(stair).out()


def zips(v):
    """An angry start: two very quick rising flicks, then a low note that buzzes
    ('zi-zi-BRRR')."""
    j = _jit(v, 4)
    a = tone(v, [(0.0, 1390 * j), (1.0, 1660 * j)], 32.0, 0.35, h=(1.0, 0.1), a=4.0, r=8.0, drive=2.0)
    b = tone(v, [(0.0, 586 * j), (1.0, 855 * j)], 34.0, 0.5, h=(1.0, 0.1), a=4.0, r=8.0, drive=2.0)
    c = fm(v, [(0.0, 440 * j), (0.15, 585 * j), (1.0, 602 * j)], v.uniform(140, 190), 50.0, 0.9, 1.0, ratio=False,
           a=6.0, r=20.0, drive=2.6)
    return Line().add(a).add(b).add(c).out()


# ---- ticks and rattle: the percussion ----------------------------------------------
def _tick(v, f0, f1, ms=60.0, amp=1.0):
    """A soft 'tok': a low note that jumps and dies at once, opened by a click."""
    N = n(ms)
    y = tone(v, [(0.0, f0), (1.0, f1)], ms, 1.0, h=(1.0, 0.12, 0.05), a=2.0, r=20.0, drive=0.9, kick=0.6)
    y = y * np.exp(-np.arange(len(y)) / n(ms * 0.4))
    C = n(9.0)
    click = v.tex.normal(0.0, 1.0, C) * np.exp(-np.arange(C) / n(2.5))
    click = np.convolve(click, np.ones(8) / 8.0, mode="same")
    y[:C] += 0.12 * min(v.grit, 2.0) * click / max(np.abs(click).max(), 1e-9)
    return amp * y[:N] / max(np.abs(y).max(), 1e-9)


def ticks(v, reps=4, period=190.0):
    """`reps` soft wooden 'tok's, each on a different low pitch - a happy little
    drum."""
    line = Line()
    for _ in range(max(1, int(reps))):
        f0 = float(v.choice([295.0, 330.0, 400.0, 530.0])) * _jit(v, 4)
        f1 = f0 * (v.uniform(1.5, 1.85) if f0 < 480.0 else v.uniform(0.85, 0.95))
        line.add(_tick(v, f0, f1, 120.0, v.uniform(0.8, 1.0)), advance_ms=period * _jit(v, 8))
    return line.out()


def rattle(v, reps=5, period=62.0):
    """A fast, low 'drrrr' - `reps` pulses at one pitch; the last one bends up."""
    j = _jit(v, 4)
    line = Line()
    reps = max(2, int(reps))
    for i in range(reps):
        end = 375.0 if i == reps - 1 else 272.0
        line.add(_tick(v, 258 * j, end * j, 46.0, v.uniform(0.85, 1.0)), advance_ms=period * _jit(v, 3))
    return line.out()


# ---- one-of-a-kind figures --------------------------------------------------------
def _hops(v, lo, hi, n_hops, rise=True):
    """A list of contour points that hop between random pitches, drifting from
    `lo` to `hi` - a warble."""
    base = lo * (hi / lo) ** (np.arange(n_hops) / max(n_hops - 1.0, 1.0))
    hz = base * v.uniform(0.86, 1.16, n_hops)
    pos = np.repeat(np.arange(n_hops + 1) / float(n_hops), 2)[1:-1]
    return list(zip(pos, np.repeat(hz, 2)))


def warble(v):
    """A low 'dup', then the low voice rising under a quick, bubbling scramble of
    high notes - a curious little 'b-blrrip?'"""
    j = _jit(v, 4)
    dup = _tick(v, 262 * j, 246 * j, 95.0, 0.8)
    N = int(v.integers(7, 10))
    high = fm(v, _hops(v, 2450 * j, 3650 * j, N), N * v.uniform(13.0, 16.0), 0.1, 0.6, 0.8, a=5.0, r=25.0,
              drive=0.4)
    high = high * _tremble(v, len(high), v.uniform(26.0, 32.0), 0.7)
    low = tone(v, [(0.0, 363 * j), (0.4, 430 * j), (0.8, 560 * j), (1.0, 700 * j)], 125.0, 0.85, h=(1.0, 0.06),
               a=10.0, r=30.0, drive=0.6, kick=0.2)
    return Line().add(dup).rest(v.uniform(130, 170)).add(min(v.body, 2.0) * low, advance_ms=0.0).add(high).out()


def wawa(v):
    """A talking 'wa-wa-ow': the low voice arches up and sinks while a second
    note above it flips to and fro, then a tiny low hum."""
    j = _jit(v, 4)
    low = fm(v, [(0.0, 300 * j), (0.2, 400 * j), (0.33, 610 * j), (0.42, 686 * j), (0.6, 600 * j), (0.78, 486 * j),
                 (0.92, 320 * j), (1.0, 215 * j)], v.uniform(470, 540), 1.37, [(0.0, 0.5), (0.4, 0.9), (1.0, 0.3)],
             1.0, a=25.0, r=90.0, drive=0.6)
    flips = [(0.0, 2150), (0.19, 2150), (0.2, 2370), (0.29, 2370), (0.3, 1620), (0.48, 1590), (0.5, 2030),
             (0.58, 2030), (0.6, 1470), (0.68, 1470), (0.7, 2150), (0.8, 1910), (1.0, 1930)]
    top = tone(v, [(u, f * j) for u, f in flips], 290.0 * _jit(v, 8), 0.45, h=(1.0, 0.05), a=12.0, r=40.0, drive=0.5)
    hum = tone(v, [(0.0, 160 * j), (1.0, 152 * j)], v.uniform(170, 230), 0.4, h=(1.0, 0.15, 0.05), a=20.0, r=60.0,
               drive=0.6, kick=0.1)
    line = Line().add(low, advance_ms=110.0).add(top)
    line.pos = len(low)
    return line.rest(v.uniform(20, 50)).add(hum).out()


def fanfare(v):
    """A rich low note that swells up and sinks, then two held, buzzing notes -
    one, and one higher. 'ooOOoo - bzzz, bzzz!'"""
    j = _jit(v, 3)
    swell = tone(v, [(0.0, 234 * j), (0.07, 560 * j), (0.14, 770 * j), (0.2, 620 * j), (0.32, 873 * j), (0.45, 850 * j),
                     (0.7, 640 * j), (1.0, 305 * j)], v.uniform(470, 530), 1.0, h=(1.0, 0.05, 0.22, 0.14, 0.05),
                 a=14.0, r=90.0, drive=0.7)
    one = fm(v, [(0.0, 1990 * j), (0.5, 2000 * j), (1.0, 2300 * j)], v.uniform(190, 230), 105.0, 2.0, 0.8, ratio=False,
             a=8.0, r=25.0, drive=0.4, air=(8600.0, 3.0, 0.1))
    two = fm(v, [(0.0, 2660 * j), (1.0, 2640 * j)], v.uniform(150, 190), 0.1, 0.6, 0.8, a=8.0, r=35.0, drive=0.4)
    return Line().add(swell).rest(v.uniform(25, 50)).add(one).rest(v.uniform(70, 110)).add(two).out()


def fan(v):
    """A drum-roll of five low taps, then two rich, glowing notes that slide
    upward - excitement boiling over."""
    j = _jit(v, 3)
    line = Line()
    for _ in range(5):
        line.add(_tick(v, 650 * j, 640 * j, 48.0, v.uniform(0.6, 0.8)), advance_ms=62.0 * _jit(v, 4))
    h = (0.45, 1.0, 0.1, 0.1, 0.1, 0.15, 0.1, 0.1, 0.12, 0.12)
    a = tone(v, [(0.0, 430 * j), (0.5, 560 * j), (1.0, 640 * j)], v.uniform(240, 280), 0.9, h=h, a=20.0, r=40.0,
             drive=0.6, ring=30.0)
    b = tone(v, [(0.0, 480 * j), (0.4, 700 * j), (0.7, 750 * j), (1.0, 600 * j)], v.uniform(280, 330), 1.0, h=h,
             a=20.0, r=70.0, drive=0.6)
    return line.add(a, advance_ms=len(a) * 1000.0 / SR - 30.0).rest(v.uniform(20, 40)).add(b).out()


def growl(v):
    """An angry mutter that climbs, snaps up into a whistle, and ends on two
    short, flat notes."""
    j = _jit(v, 3)
    mutter = fm(v, [(0.0, 610 * j), (0.25, 595 * j), (0.45, 830 * j), (0.62, 1040 * j), (0.8, 970 * j), (1.0, 1000 * j)],
                v.uniform(430, 490), 63.0, 1.3, 1.0, ratio=False, a=14.0, r=25.0, drive=1.4)
    snap = tone(v, [(0.0, 1380 * j), (0.25, 1500 * j), (0.6, 2400 * j), (0.85, 3090 * j), (1.0, 3150 * j)],
                v.uniform(170, 200), 0.6, h=(1.0, 0.06), a=8.0, r=25.0, drive=0.7)
    one = tone(v, [(0.0, 703 * j), (1.0, 680 * j)], v.uniform(110, 140), 0.8, h=(1.0, 0.12, 0.05), a=8.0, r=25.0, drive=1.0)
    two_pts, two_ms = [(0.0, 1934 * j), (1.0, 1885 * j)], v.uniform(110, 140)
    two = tone(v, two_pts, two_ms, 0.7, h=(1.0, 0.05), a=8.0, r=30.0, drive=0.7) + _under(v, two_pts, two_ms, 0.7, 0.5, r=30.0)
    return (Line().add(mutter).add(snap).rest(v.uniform(50, 80)).add(one).rest(v.uniform(60, 90)).add(two).out())


def drone(v):
    """A short, reedy, buzzing note that leans upward - 'nnnn?'"""
    j = _jit(v, 4)
    return fm(v, [(0.0, 414 * j), (0.4, 414 * j), (0.75, 470 * j), (1.0, 535 * j)], v.uniform(300, 360), 1.0,
              [(0.0, 4.2), (0.6, 3.4), (1.0, 1.5)], 1.0, a=12.0, r=110.0, drive=0.5, shape=[(0.0, 1.0), (0.6, 0.8), (1.0, 0.3)])


# name -> a ready-to-audition version of each block
BLOCKS = {
    "chatter": lambda v: chatter(v, 10),
    "glide": glide_run,
    "word": glide_word,
    "question": glide_question,
    "boopbip": boopbip,
    "chirp": lambda v: chirps(v, 3),
    "bell": bell_call,
    "sweep": sweep,
    "tune": tune,
    "arch": arch,
    "hoot": hoot,
    "ping": lambda v: pings(v, 3),
    "gallop": gallop,
    "purr": purr,
    "babble": babble,
    "stairs": stairs,
    "scanner": scanner,
    "burr": lambda v: burrs(v, 4),
    "sing": sing_call,
    "moan": moan,
    "wow": wow,
    "swoop": swoop,
    "pew": pew,
    "tumble": tumble,
    "zips": zips,
    "ticks": ticks,
    "rattle": rattle,
    "warble": warble,
    "wawa": wawa,
    "fanfare": fanfare,
    "fan": fan,
    "growl": growl,
    "drone": drone,
}


def _register_walk():
    from .walk import turn_block, walk_block          # (walk.py builds on this module's helpers)
    BLOCKS["walk"] = walk_block
    BLOCKS["turn"] = turn_block


_register_walk()
