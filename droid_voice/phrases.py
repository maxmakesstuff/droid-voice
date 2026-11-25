"""Moods: small grammars that string blocks into whole utterances.

Each mood is a function (v, energy) -> raw audio. `energy` runs 0..1 and 0.5
is the neutral, ear-approved sound. Energy steers the *phrasing* - tempo, how
many syllables, how often accents and chirps happen, which blocks get picked -
and never the inner recipe of a block.
"""
from . import blocks as B
from .dsp import Line, cat, sil
from .dsp import tone as _plain_tone


def tone(v, points, ms, amp=1.0, **kw):
    """A sung note; whistled ones (above 1 kHz) carry the low second voice."""
    y = _plain_tone(v, points, ms, amp, **kw)
    if max(f for _, f in points) > 1000.0:
        y = y + B._under(v, points, ms, amp, 0.45, r=kw.get("r", 20.0))      # (same length: same ms, no ring)
    return y


def _tempo(energy):
    return 0.8 + 0.4 * energy          # 0.8x .. 1.2x; durations and gaps are divided by it


def _count(v, lo, hi, energy):
    """Syllable/repeat count that grows with energy, with +-1 of chance."""
    return max(1, int(round(lo + (hi - lo) * energy)) + int(v.integers(-1, 2)))


def _chirp_tag(v):
    return B.chirp_thump(v)


def happy(v, energy):
    t = _tempo(energy)
    parts = [B.chatter(v, _count(v, 5, 11, energy), t, accent_p=0.10 + 0.15 * energy)]
    roll = v.random()
    if roll < 0.35 + 0.3 * energy:                       # a chirp to finish
        parts += [sil(v.uniform(70, 120) / t), _chirp_tag(v)]
        if energy > 0.6 and v.random() < 0.5:
            parts += [sil(v.uniform(150, 210) / t), _chirp_tag(v)]
    elif roll > 0.85:                                    # or a little rising run
        parts += [sil(v.uniform(80, 130) / t), B.glide_run(v, int(v.integers(3, 5)), t)]
    return cat(*parts)


def hello(v, energy):
    t = _tempo(energy)
    calls = 2 if v.random() < 0.25 + 0.4 * energy else 1
    return cat(B.bell_call(v, calls), sil(v.uniform(120, 170) / t),
               B.chatter(v, _count(v, 4, 8, energy), t))


def curious(v, energy):
    t = _tempo(energy)
    if v.random() < 0.3:
        lead = B.glide_word(v, ms=v.uniform(380, 520) / t)
    else:
        lead = B.chatter(v, _count(v, 3, 5, energy), t, accent_p=0.05)
    return cat(lead, sil(v.uniform(100, 160) / t), B.glide_question(v))


def excited(v, energy):
    t = _tempo(energy)
    parts = [B.sweep(v, 400.0 / t), sil(v.uniform(50, 80) / t),
             B.chatter(v, _count(v, 5, 9, energy), t, accent_p=0.25), sil(v.uniform(70, 110) / t)]
    parts.append(B.chirps(v, 1 + int(v.random() < 0.3 + 0.5 * energy), gap=190.0 / t))
    parts += [sil(v.uniform(90, 140) / t), B.glide_run(v, int(v.integers(4, 7)), t)]
    return cat(*parts)


def sad(v, energy):
    t = _tempo(energy)
    j = v.uniform(0.94, 1.06)
    parts = [tone(v, [(0.0, 900 * j), (0.3, 950 * j), (1.0, 520 * j)], v.uniform(470, 560) / t, 1.0,
                  h=(1.0, 0.1), r=120.0, vib=0.012),
             sil(v.uniform(150, 220) / t),
             tone(v, [(0.0, 640 * j), (1.0, 410 * j)], v.uniform(380, 460) / t, 0.7,
                  h=(1.0, 0.1), r=150.0, vib=0.015)]
    if v.random() < 0.35:                              # a last small sigh
        parts += [sil(v.uniform(180, 260) / t),
                  tone(v, [(0.0, 470 * j), (1.0, 360 * j)], v.uniform(260, 340) / t, 0.45,
                       h=(1.0, 0.1), r=140.0, vib=0.015)]
    return cat(*parts)


def beatbox(v, energy):
    t = _tempo(energy)
    # counts come from the seed alone so energy only changes the tempo
    parts = [B.boopbip(v, int(v.integers(3, 5)), 332.0 / t),
             B.chirps(v, int(v.integers(2, 4)), gap=200.0 / t), sil(170.0 / t),
             B.boop(v), sil(80.0 / t), B.boop(v)]
    if v.random() < 0.6:
        parts += [sil(140.0 / t), B.sweep(v, 400.0 / t)]
    return cat(*parts)


def alert(v, energy):
    t = _tempo(energy)
    if v.random() < 0.5:
        one = lambda: B.chirp(v, ms=100.0 / t)
    else:
        j = v.uniform(0.95, 1.05)
        one = lambda: tone(v, [(0.0, 1200 * j), (0.7, 2000 * j), (1.0, 2100 * j)], 120.0 / t, 0.8, a=5.0, r=30.0)
    first = one()
    if v.random() < 0.3 + 0.4 * energy:                # startled twice
        return cat(first, sil(v.uniform(60, 90) / t), one())
    return first


def yes(v, energy):
    t = _tempo(energy)
    j = v.uniform(0.94, 1.06)
    return cat(tone(v, [(0.0, 900 * j), (1.0, 1150 * j)], v.uniform(80, 100) / t, 0.8),
               sil(v.uniform(50, 70) / t),
               tone(v, [(0.0, 1300 * j), (0.6, 1700 * j), (1.0, 1750 * j)], v.uniform(120, 145) / t, 1.0, r=35.0))


def no(v, energy):
    t = _tempo(energy)
    j = v.uniform(0.94, 1.06)
    return cat(tone(v, [(0.0, 1400 * j), (1.0, 1150 * j)], v.uniform(100, 120) / t, 1.0),
               sil(v.uniform(60, 80) / t),
               tone(v, [(0.0, 1000 * j), (0.5, 800 * j), (1.0, 720 * j)], v.uniform(160, 190) / t, 0.9, r=60.0))


def whistle(v, energy):
    """The whistled signature phrase, sometimes announced by a 'whee'."""
    t = _tempo(energy)
    parts = []
    if v.random() < 0.3 + 0.3 * energy:
        parts += [B.arch(v), sil(v.uniform(20, 60) / t)]
    parts.append(B.tune(v, t))
    return cat(*parts)


def trot(v, energy):
    """Galloping low notes with a 'whee' thrown over the last of them, then the
    whistled phrase - on the move and pleased about it."""
    t = _tempo(energy)
    line = Line().add(B.gallop(v, 2 * _count(v, 2, 4, energy), 165.0 / t))
    line.back(v.uniform(260, 340)).add(B.arch(v, hum=False, amp=0.7))
    line.rest(v.uniform(60, 110) / t).add(B.tune(v, t, tail=False))
    return line.out()


def grumble(v, energy):
    """A rough purr, then a short whistled remark - mild protest."""
    t = _tempo(energy)
    parts = [B.purr(v), sil(v.uniform(60, 110) / t)]
    if v.random() < 0.35 + 0.4 * energy:
        parts.append(B.tune(v, t, lead="low", tail=False))
    else:
        parts.append(B.hoot(v))
    return cat(*parts)


def babble(v, energy):
    """Rough talking with a small whistle on top, closed by a low hoot."""
    t = _tempo(energy)
    line = Line().add(B.babble(v, _count(v, 4, 8, energy), t))
    end = line.pos
    line.pos = int(end * v.uniform(0.25, 0.5))
    line.add(B.arch(v, big=False, hum=False, amp=0.6))
    line.pos = max(end, line.pos)
    line.rest(v.uniform(90, 180) / t).add(B.hoot(v))
    return line.out()


def scan(v, energy):
    """Sonar pings, then three climbing notes when the answer comes in."""
    t = _tempo(energy)
    return cat(B.pings(v, _count(v, 2, 4, energy), 850.0 / t), sil(v.uniform(250, 400) / t), B.stairs(v, t))


def angry(v, energy):
    """Quick rising flicks into a buzzing low note, then a rattle or a clipped
    whistle - cross, and saying so."""
    t = _tempo(energy)
    roll = v.random()
    if roll < 0.2:                                       # a muttered growl says it all
        return B.growl(v)
    parts = [B.zips(v), sil(v.uniform(30, 60) / t)]
    roll = v.random()
    if roll < 0.4:
        parts.append(B.rattle(v, _count(v, 4, 7, energy), 62.0 / t))
    elif roll < 0.8:
        parts.append(B.tune(v, t, lead="high", tail=False))
    else:
        parts += [B.burr(v), sil(v.uniform(40, 70) / t), B.rattle(v, 4, 62.0 / t)]
    if v.random() < 0.25 + 0.4 * energy:
        parts += [sil(v.uniform(50, 90) / t), B.zips(v)]
    return cat(*parts)


def bored(v, energy):
    """A long 'peeew' that peters out in a stutter, or a held, hollow 'aaah'."""
    roll = v.random()
    if roll < 0.15:
        return cat(B.drone(v), sil(v.uniform(150, 250)), B.hoot(v, 0.6))
    if roll < 0.6:
        return B.pew(v, _count(v, 5, 8, energy))
    parts = [B.sing_call(v)]
    if v.random() < 0.4:
        parts += [sil(v.uniform(120, 200)), B.hoot(v, 0.7)]
    return cat(*parts)


def worried(v, energy):
    """A sinking 'oooh', or a high note that tumbles down a staircase."""
    t = _tempo(energy)
    roll = v.random()
    if roll < 0.4:
        return B.moan(v)
    if roll < 0.75:
        return cat(B.tumble(v), sil(v.uniform(120, 200) / t), B.hoot(v, 0.6))
    j = v.uniform(0.96, 1.04)
    return cat(B.hoot(v, 0.7), sil(v.uniform(250, 350) / t),
               B.sing(v, 880.0 * j, v.uniform(620, 740) / t, fall=0.76, index=0.5))


def amazed(v, energy):
    """One long 'woooOOOooow'; when lively, a swoop first."""
    t = _tempo(energy)
    if v.random() < 0.2 + 0.4 * energy:
        return cat(B.swoop(v, 1), sil(v.uniform(80, 140) / t), B.wow(v, 1400.0 / t))
    return B.wow(v, 1400.0 / t)


def cheer(v, energy):
    """'pi-BRRT pi-BRRT' - buzzing blocks under bright notes, often rounded off
    with a 'whee' or a few happy 'tok's."""
    t = _tempo(energy)
    lead = v.random()
    if lead < 0.15:
        return B.fan(v)
    if lead < 0.3:
        return B.fanfare(v)
    parts = [B.burrs(v, _count(v, 2, 5, energy), 200.0 / t)]
    roll = v.random()
    if roll < 0.35:
        parts += [sil(v.uniform(60, 110) / t), B.arch(v, tail=True)]
    elif roll < 0.7:
        parts += [sil(v.uniform(60, 110) / t), B.ticks(v, int(v.integers(3, 5)), 190.0 / t)]
    return cat(*parts)


def play(v, energy):
    """A buzz, a hoot and two swoops - 'come on, play with me'."""
    t = _tempo(energy)
    opening = B.warble(v) if v.random() < 0.4 else (B.wawa(v) if v.random() < 0.3 else B.burr(v))
    parts = [opening, sil(v.uniform(200, 300) / t), B.hoot(v), sil(v.uniform(120, 200) / t),
             B.swoop(v, 1 + int(v.random() < 0.4 + 0.4 * energy), 365.0 / t)]
    return cat(*parts)


MOODS = {
    "happy": happy, "hello": hello, "curious": curious, "excited": excited, "sad": sad,
    "beatbox": beatbox, "alert": alert, "yes": yes, "no": no,
    "whistle": whistle, "trot": trot, "grumble": grumble, "babble": babble, "scan": scan,
    "angry": angry, "bored": bored, "worried": worried, "amazed": amazed, "cheer": cheer, "play": play,
}
