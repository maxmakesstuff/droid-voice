"""The composer: lively phrases for every state the robot can be in.

The moods in `phrases.py` string two or three blocks together. Real droid talk
is busier than that: several things sound at once, one sound hands over to the
next without a pause, the pitch of a phrase leans somewhere, one moment is the
loud one, and it ends on a punchline. This module builds phrases that way.

A phrase is: an opener, a few body gestures, a punchline. Each state names the
pools those are drawn from, how tightly they are packed, whether the phrase
leans upward or downward, and how often a low sound joins a high one. The
gestures are the existing blocks and voices, unchanged - only the way they are
put together is new. Nothing here follows any particular recording; the rules
are general ones (layering, overlap, contrast, accent, ending).
"""
import numpy as np

from . import blocks as B
from .dsp import SR, Line, fm, n, tone
from .render import transpose


# ---- gestures: small things to say -------------------------------------------
def _note(v, f0, f1=None, ms=None, amp=0.8):
    """One short whistled note with the low second voice."""
    j = 1.0 + v.uniform(-0.02, 0.02)
    f1 = f0 if f1 is None else f1
    ms = v.uniform(45, 85) if ms is None else ms
    pts = [(0.0, f0 * j), (1.0, f1 * j)]
    return tone(v, pts, ms, amp, h=(1.0, 0.07, 0.02), a=6.0, r=18.0, drive=0.8, ring=20.0) + B._under(v, pts, ms, amp, ring=20.0)


def _notes(v, f=1975.0, count=None):
    """Two to four quick notes on one pitch - 'di-di-di'."""
    line = Line()
    for _ in range(int(v.integers(2, 5)) if count is None else count):
        ms = v.uniform(36, 50)
        line.add(_note(v, f, f * v.uniform(0.985, 1.01), ms, v.uniform(0.5, 0.8)), advance_ms=ms)
        line.rest(v.uniform(34, 48))
    return line.out()


def _slide(v, f0, f1, ms=None, amp=0.9):
    """A whistle sliding from one pitch to another, with the low voice."""
    j = 1.0 + v.uniform(-0.03, 0.03)
    ms = v.uniform(95, 140) if ms is None else ms
    pts = [(0.0, f0 * j), (0.3, f0 * j * (f1 / f0) ** 0.15), (0.75, f0 * j * (f1 / f0) ** 0.85), (1.0, f1 * j)]
    return tone(v, pts, ms, amp, h=(1.0, 0.07, 0.02), a=6.0, r=28.0, drive=0.8) + B._under(v, pts, ms, amp, r=28.0)


def _trill(v, hi=2150.0, lo=1600.0):
    """Two whistle pitches flipping to and fro very fast."""
    j = 1.0 + v.uniform(-0.03, 0.03)
    flips = int(v.integers(4, 8))
    hz = np.where(np.arange(flips) % 2 == 0, hi, lo) * j * v.uniform(0.97, 1.03, flips)
    pos = np.repeat(np.arange(flips + 1) / float(flips), 2)[1:-1]
    pts = list(zip(pos, np.repeat(hz, 2)))
    ms = flips * v.uniform(38.0, 52.0)
    return tone(v, pts, ms, 0.75, h=(1.0, 0.05), a=8.0, r=30.0, drive=0.6) + B._under(v, [(0.0, lo * j), (1.0, lo * j)], ms, 0.75, 0.5, r=30.0)


def _pip(v, count=1):
    """One or two bright, sparkling little notes."""
    line = Line()
    for _ in range(count):
        j = 1.0 + v.uniform(-0.03, 0.03)
        line.add(fm(v, [(0.0, 2960 * j), (1.0, 3000 * j)], v.uniform(50.0, 68.0), 0.105, 0.5, 0.6, a=6.0, r=14.0,
                    air=(9300.0 * j, 1.5, 0.7))).rest(v.uniform(30, 55))
    return line.out()


def _low(v, f0, f1, ms=None, amp=0.9):
    """The low voice on its own: a short round note that slides."""
    j = 1.0 + v.uniform(-0.04, 0.04)
    ms = v.uniform(90, 150) if ms is None else ms
    return tone(v, [(0.0, f0 * j), (0.6, (f0 * f1) ** 0.5 * j), (1.0, f1 * j)], ms, amp, h=(1.0, 0.06), a=10.0, r=35.0,
                drive=0.7, kick=0.25)


def _aah(v, f0=1035.0, ms=None, fall=1.0, index=2.0):
    return B.sing(v, f0, v.uniform(150, 240) if ms is None else ms, 0.9, fall=fall, index=index)


def _sigh(v):
    """A short sinking 'ooh'."""
    j = 1.0 + v.uniform(-0.04, 0.04)
    return fm(v, [(0.0, 900 * j), (0.4, 700 * j), (1.0, 430 * j)], v.uniform(260, 360), 0.42,
              [(0.0, 1.0), (0.4, 0.5), (1.0, 0.15)], 0.9, a=16.0, r=80.0, drive=0.3, shape=[(0.0, 0.9), (0.4, 1.0), (1.0, 0.4)])


def _buzz_note(v, f=2000.0):
    """A held note with a fast buzz in it."""
    j = 1.0 + v.uniform(-0.03, 0.03)
    return fm(v, [(0.0, f * j), (1.0, f * j * v.uniform(0.98, 1.1))], v.uniform(120, 200), 105.0, 2.0, 0.8, ratio=False,
              a=8.0, r=25.0, drive=0.4, air=(8600.0, 3.0, 0.1))


# name -> (maker, kind). The kind decides what may be layered with what:
# H = high and bright, M = middle (whistles), L = low, P = percussion, W = wide (fills everything)
GESTURES = {
    "chat":    (lambda v: B.chatter(v, int(v.integers(2, 5)), 1.2, accent_p=0.25), "W"),
    "chat_long": (lambda v: B.chatter(v, int(v.integers(5, 9)), 1.15, accent_p=0.2), "W"),
    "burr":    (lambda v: B.burr(v), "W"),
    "piburr":  (lambda v: B.burrs(v, 1), "W"),
    "piburr2": (lambda v: B.burrs(v, 2), "W"),
    "pip":     (lambda v: _pip(v, 1), "H"),
    "pips":    (lambda v: _pip(v, 2), "H"),
    "whee":    (lambda v: B.arch(v, hum=False, tail=False), "M"),
    "whee_burr": (lambda v: B.arch(v, tail=True), "W"),
    "whee_small": (lambda v: B.arch(v, big=False, hum=False), "M"),
    "notes":   (lambda v: _notes(v), "M"),
    "notes_low": (lambda v: _notes(v, 1440.0, 2), "M"),
    "note_hi": (lambda v: _note(v, 2140.0, 2020.0, v.uniform(55, 80)), "M"),
    "up":      (lambda v: _slide(v, 1340.0, 2510.0), "M"),
    "down":    (lambda v: _slide(v, 2690.0, 2195.0, v.uniform(85, 105), 1.0), "M"),
    "ask":     (lambda v: _slide(v, 1500.0, 2350.0, v.uniform(130, 170)), "M"),
    "drop":    (lambda v: _slide(v, 1820.0, 1345.0, v.uniform(150, 200)), "M"),
    "trill":   (lambda v: _trill(v), "M"),
    "trill_hi": (lambda v: _trill(v, 2700.0, 2200.0), "M"),
    "tune":    (lambda v: B.tune(v, 1.1, tail=False), "M"),
    "chirp":   (lambda v: B.chirp_thump(v), "M"),
    "bell":    (lambda v: B.bell(v, 2075.0 * (1.0 + v.uniform(-0.015, 0.015)), v.uniform(180, 320), 0.9), "M"),
    "grace":   (lambda v: B.bell(v, 2290.0, v.uniform(60, 72), 0.6, bend=0.05), "M"),
    "sweep":   (lambda v: B.sweep(v, v.uniform(300, 400)), "M"),
    "glide":   (lambda v: B.glide_run(v, int(v.integers(3, 5)), 1.15), "M"),
    "swoop":   (lambda v: B.swoop(v, 1), "H"),
    "buzz_note": (lambda v: _buzz_note(v), "M"),
    "buzz_note_hi": (lambda v: _buzz_note(v, 2640.0), "M"),
    "warble":  (lambda v: B.warble(v), "W"),
    "aah":     (lambda v: _aah(v), "M"),
    "aah_low": (lambda v: _aah(v, 880.0, None, 0.9, 1.2), "M"),
    "aah_long": (lambda v: _aah(v, 1035.0, v.uniform(420, 620)), "M"),
    "aah_fall": (lambda v: _aah(v, 900.0, v.uniform(380, 560), 0.74, 0.6), "M"),
    "sigh":    (lambda v: _sigh(v), "M"),
    "moan":    (lambda v: B.moan(v), "W"),
    "drone":   (lambda v: B.drone(v), "L"),
    "wow":     (lambda v: B.wow(v, v.uniform(900, 1300)), "W"),
    "pew":     (lambda v: B.pew(v, int(v.integers(3, 6))), "W"),
    "tumble":  (lambda v: B.tumble(v), "M"),
    "zips":    (lambda v: B.zips(v), "W"),
    "growl":   (lambda v: B.growl(v), "W"),
    "purr":    (lambda v: B.purr(v), "L"),
    "babble":  (lambda v: B.babble(v, int(v.integers(3, 6)), 1.1), "W"),
    "hoot":    (lambda v: B.hoot(v), "L"),
    "hoot2":   (lambda v: Line().add(B.hoot(v, 0.8)).rest(v.uniform(40, 80)).add(B.hoot(v)).out(), "L"),
    "boop":    (lambda v: B.boop(v), "L"),
    "boops":   (lambda v: B.gallop(v, int(v.integers(2, 5))), "L"),
    "ping":    (lambda v: B.ping(v), "L"),
    "rise":    (lambda v: _low(v, 350.0, 700.0), "L"),
    "fall":    (lambda v: _low(v, 600.0, 215.0), "L"),
    "hum":     (lambda v: _low(v, 400.0, 420.0, v.uniform(200, 320), 0.6), "L"),
    "tok":     (lambda v: B.ticks(v, 1), "P"),
    "toks":    (lambda v: B.ticks(v, int(v.integers(2, 4)), 150.0), "P"),
    "rattle":  (lambda v: B.rattle(v, int(v.integers(3, 6))), "P"),
    "beat":    (lambda v: B.boopbip(v, 2, 300.0), "L"),
}
_UNDER = ("rise", "fall", "hoot", "boop", "hum", "tok")       # what may slip in under a bright gesture


# ---- states: what the robot may want to say ------------------------------------
# name: (what it is, openers, body, punchlines, body count at calm..lively, gap ms (negative = overlap),
#        lean: semitones the phrase climbs (+) or sinks (-) per gesture, pitch shift of the whole phrase,
#        chance that a low sound joins a bright one)
def _s(what, opens, body, ends, count=(1, 3), gap=(-25, 25), lean=0.0, shift=0.0, under=0.35):
    return dict(what=what, opens=opens.split(), body=body.split(), ends=ends.split(), count=count, gap=gap,
                lean=lean, shift=shift, under=under)


STATES = {
    # greeting and company
    "greet":      _s("hello there!", "grace pips chat", "bell chat notes whee_small pip", "whee_burr up piburr tune", (1, 3), (-30, 20), 0.6, 0.0, 0.4),
    "goodbye":    _s("bye-bye", "notes bell chat", "down chat note_hi drop", "drop hoot aah_fall fall", (1, 2), (-10, 50), -0.8, 0.0, 0.3),
    "call":       _s("hey, over here!", "pips up zips", "notes up whee pip", "whee up swoop buzz_note_hi", (1, 2), (-30, 10), 1.0, 1.0, 0.3),
    "thanks":     _s("thank you", "chat notes_low grace", "bell whee_small chat trill", "whee_burr bell tune", (1, 2), (-20, 30), 0.4, 0.0, 0.4),
    "sorry":      _s("oh, sorry", "sigh drop hum", "notes_low drop aah_low", "fall hoot aah_fall", (0, 2), (10, 70), -0.8, -1.0, 0.3),
    "love":       _s("being petted", "purr hum aah_low", "trill whee_small aah purr chat", "whee_small aah_long trill", (1, 3), (-40, 20), 0.3, 0.0, 0.5),
    "tickled":    _s("giggling", "pips trill chat", "trill pip toks trill_hi notes whee_small", "whee_burr trill_hi piburr", (2, 4), (-45, 5), 0.7, 1.0, 0.5),
    # good feelings
    "joy":        _s("happy", "chat pips piburr", "piburr whee notes trill pip chat", "whee_burr piburr2 tune swoop", (2, 4), (-40, 10), 0.6, 0.5, 0.5),
    "excited":    _s("can hardly sit still", "zips pips chat piburr", "piburr notes trill_hi pip boops chat whee", "whee_burr swoop piburr2 glide", (3, 5), (-50, 0), 0.9, 1.0, 0.55),
    "proud":      _s("look what I did", "boop notes chat", "up buzz_note aah bell", "buzz_note_hi whee_burr aah_long", (1, 2), (-20, 30), 0.8, 0.0, 0.45),
    "celebrate":  _s("hooray!", "piburr zips pips", "piburr2 toks whee trill_hi boops notes", "swoop whee_burr piburr2 wow", (3, 5), (-50, 0), 0.8, 1.0, 0.6),
    "laugh":      _s("laughing", "trill pips notes", "trill notes trill_hi pip toks", "trill_hi whee_small piburr", (2, 4), (-40, 0), 0.5, 0.5, 0.4),
    "amazed":     _s("whoa!", "pip rise hum", "ask whee up", "wow swoop whee_burr", (0, 2), (-20, 30), 1.0, 0.0, 0.4),
    "playful":    _s("come on, play!", "boops chat warble", "trill boops pip whee_small toks notes", "swoop whee tune piburr", (2, 4), (-40, 10), 0.5, 0.5, 0.55),
    "content":    _s("all is well", "hum purr chat", "notes_low aah_low whee_small bell", "aah bell whee_small", (0, 2), (0, 60), 0.0, -0.5, 0.4),
    "sing":       _s("humming a tune", "notes bell", "tune notes up down trill bell", "tune whee bell", (2, 4), (0, 50), 0.3, 0.0, 0.3),
    # asking and thinking
    "curious":    _s("what is that?", "hum chat warble", "notes ask rise whee_small trill", "ask whee_small up", (1, 3), (-20, 40), 0.8, 0.0, 0.45),
    "question":   _s("asking", "notes chat hum", "notes_low rise note_hi", "ask up", (0, 2), (-10, 40), 1.0, 0.0, 0.35),
    "confused":   _s("huh?", "drone warble hum", "trill drop ask notes_low warble", "ask drone drop", (1, 3), (0, 70), 0.0, -0.5, 0.3),
    "thinking":   _s("working on it", "hum toks notes_low", "toks notes_low hum ping trill", "notes_low ping hum", (2, 4), (20, 110), 0.0, -0.5, 0.3),
    "searching":  _s("looking around", "ping hum", "ping notes_low rise ping", "ask ping rise", (1, 3), (60, 200), 0.3, 0.0, 0.2),
    "found":      _s("there it is!", "pips ping zips", "up notes pip", "whee_burr piburr buzz_note_hi", (1, 2), (-30, 10), 1.0, 0.5, 0.45),
    "listening":  _s("I'm listening", "hum notes_low", "hum notes_low", "ask rise note_hi", (0, 1), (30, 90), 0.5, 0.0, 0.2),
    # yes and no
    "yes":        _s("yes!", "notes pip boop", "up note_hi", "up whee_small buzz_note", (0, 1), (-20, 20), 1.2, 0.0, 0.4),
    "no":         _s("no", "notes_low drone hoot", "drop notes_low", "drop fall hoot2", (0, 1), (0, 40), -1.2, -0.5, 0.3),
    "ok":         _s("got it", "notes boop", "note_hi", "note_hi boop bell", (0, 1), (-10, 30), 0.3, 0.0, 0.4),
    "done":       _s("finished!", "notes boops", "up notes", "bell whee_burr buzz_note_hi", (0, 2), (-20, 30), 0.8, 0.0, 0.4),
    "error":      _s("that did not work", "drone zips rattle", "drop rattle notes_low", "fall hoot2 drone", (0, 2), (0, 50), -1.0, -1.0, 0.3),
    # bad feelings
    "sad":        _s("sad", "sigh aah_fall hum", "sigh drop aah_low", "aah_fall fall moan", (0, 2), (40, 160), -1.0, -2.0, 0.25),
    "worried":    _s("uh-oh", "hum notes_low sigh", "trill drop sigh tumble", "aah_fall tumble drop", (1, 2), (0, 70), -0.6, 0.0, 0.3),
    "scared":     _s("frightened", "zips pips trill_hi", "trill_hi notes pip tumble", "tumble swoop drop", (1, 3), (-40, 10), -0.4, 2.0, 0.35),
    "startled":   _s("eek!", "zips pip chirp", "pip", "swoop whee tumble", (0, 1), (-30, 0), 0.0, 2.0, 0.4),
    "angry":      _s("cross", "zips growl rattle", "rattle zips burr notes drop", "growl rattle burr", (1, 3), (-30, 20), -0.3, -0.5, 0.3),
    "grumpy":     _s("grumbling", "purr drone growl", "purr notes_low drop babble", "hoot2 drone fall", (1, 2), (10, 80), -0.5, -1.5, 0.3),
    "annoyed":    _s("oh come on", "drone rattle notes_low", "drop rattle trill notes_low", "drop burr hoot", (1, 2), (0, 50), -0.5, -0.5, 0.3),
    "impatient":  _s("hurry up", "toks rattle notes", "rattle notes toks trill", "ask drop buzz_note", (2, 4), (-20, 30), 0.3, 0.5, 0.35),
    "bored":      _s("nothing to do", "drone hum sigh", "aah_fall notes_low hum", "pew aah_fall fall", (0, 1), (60, 180), -0.5, -1.0, 0.2),
    "shy":        _s("bashful", "hum notes_low", "whee_small notes_low trill", "whee_small aah_low hum", (0, 2), (30, 100), 0.0, 0.5, 0.25),
    "ouch":       _s("that hurt", "zips chirp", "trill_hi drop", "tumble aah_fall drop", (0, 1), (-30, 10), -0.8, 1.0, 0.3),
    "dizzy":      _s("after a tumble", "warble trill drone", "trill warble drop trill_hi", "tumble moan drone", (1, 3), (-20, 40), -0.4, 0.0, 0.35),
    # the body
    "wake":       _s("waking up", "hum drone fall", "rise notes_low aah_low", "up whee_small ask", (1, 2), (30, 120), 1.2, -1.0, 0.3),
    "sleepy":     _s("tired", "sigh hum aah_fall", "aah_fall hum sigh", "fall aah_fall hoot", (0, 2), (60, 200), -1.0, -2.0, 0.2),
    "yawn":       _s("yawning", "rise hum", "aah_long", "aah_fall sigh moan", (0, 1), (-30, 20), -1.0, -1.5, 0.3),
    "sleep":      _s("good night", "hum sigh", "hum aah_fall", "fall hoot hum", (0, 1), (100, 260), -1.2, -2.5, 0.2),
    "power_on":   _s("starting up", "boop ping toks", "rise notes up glide", "whee_burr buzz_note_hi bell", (1, 3), (-10, 50), 1.2, 0.0, 0.4),
    "power_off":  _s("shutting down", "notes bell", "drop notes_low fall", "aah_fall fall hoot", (1, 2), (20, 90), -1.2, 0.0, 0.3),
    "low_battery": _s("running out of power", "ping drone hum", "notes_low sigh ping", "aah_fall fall drone", (0, 2), (60, 180), -0.9, -2.0, 0.2),
    "lifted":     _s("picked up", "pip rise zips", "trill_hi ask notes", "swoop whee ask", (0, 2), (-30, 20), 0.9, 1.5, 0.35),
    "put_down":   _s("back on the ground", "boop tok hum", "notes_low boop", "hoot boop bell", (0, 1), (10, 60), -0.4, 0.0, 0.4),
    "walking":    _s("on the move", "boops beat", "boops pip notes whee_small beat", "whee tune pip", (1, 3), (-30, 20), 0.3, 0.0, 0.5),
    "effort":     _s("pushing hard", "growl purr boops", "boops rattle purr", "buzz_note fall hoot", (1, 2), (-10, 40), 0.4, -1.0, 0.4),
    "alert":      _s("attention!", "zips pips chirp", "notes pip", "up buzz_note_hi whee", (0, 1), (-30, 10), 0.8, 1.0, 0.35),
    "scan":       _s("scanning", "ping", "ping notes_low", "glide up bell", (2, 3), (120, 320), 0.5, 0.0, 0.15),
    "chatter":    _s("just talking", "chat chat_long babble", "chat notes trill babble pip whee_small chat_long", "whee_burr tune chat ask", (2, 4), (-30, 40), 0.0, 0.0, 0.4),
}


def _count(v, lo, hi, energy):
    """How many body gestures: few. A lively phrase is not a long one - it is a
    short one in which every gesture is different from the one before."""
    return max(0, int(round(lo + (hi - lo) * 0.6 * energy)) + int(v.integers(-1, 1)) * (hi > lo))


def _pick(v, pool, last):
    """A gesture from `pool` that is not `last` and, if possible, of another kind
    (after something bright comes something low or wide, and so on)."""
    other = [g for g in pool if g != last and GESTURES[g][1] != GESTURES[last][1]] if last else pool
    same = [g for g in pool if g != last]
    return str(v.choice(other or same or pool))


def compose(v, state, energy=0.5):
    """One phrase for `state` (a name from STATES). `energy` 0..1 packs it
    tighter and makes it longer; 0.5 is the neutral way of saying it."""
    s = STATES[state]
    tempo = 0.85 + 0.3 * energy
    names = [_pick(v, s["opens"], None)]
    for _ in range(_count(v, s["count"][0], s["count"][1], energy)):
        names.append(_pick(v, s["body"], names[-1]))
    names.append(_pick(v, s["ends"], names[-1]))
    loud = len(names) - 1 if v.random() < 0.6 else int(v.integers(0, len(names)))   # the loud moment
    line = Line()
    end = 0
    for i, name in enumerate(names):
        make, kind = GESTURES[name]
        y = make(v)
        joined = str(v.choice(_UNDER))
        under = GESTURES[joined][0](v)
        with_under = v.random() < s["under"]
        gap = v.uniform(*s["gap"]) / tempo
        y = transpose(y, s["shift"] + s["lean"] * (i - (len(names) - 1) / 2.0))
        y = y * (1.0 if i == loud else v.uniform(0.55, 0.85))
        if i:           # one gesture hands over to the next: they overlap a little more often than not
            line.pos = max(0, end + int((gap - 30.0) * SR / 1000.0), end - int(0.45 * len(y)))
        start = line.pos
        if with_under and kind in ("H", "M"):          # a low sound slips in underneath
            line.add(0.6 * under[:len(y)], advance_ms=0.0)
            line.pos = start
        line.add(y)
        end = start + len(y)
    return line.out()
