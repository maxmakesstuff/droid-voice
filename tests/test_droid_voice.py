"""
Standalone tests for the droid_voice synthesizer (no pytest; numpy only -> runs off-robot).

Run:  python3 tests/test_droid_voice.py
"""
import os
import platform
import sys
import tempfile
import time
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import droid_voice  # noqa: E402
from droid_voice import blocks, dsp, phrases, render  # noqa: E402

SR = dsp.SR


def _rng(seed=0, **knobs):
    return dsp.Voice(seed, **knobs)


def _spectrum(y):
    mag = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    return np.fft.rfftfreq(len(y), 1.0 / SR), mag


def _band_share(y, lo, hi):
    f, mag = _spectrum(y)
    p = mag ** 2
    return p[(f >= lo) & (f < hi)].sum() / p.sum()


def _peak_hz(y):
    f, mag = _spectrum(y)
    return f[np.argmax(mag)]


def _centroid(y):
    f, mag = _spectrum(y)
    return (f * mag ** 2).sum() / (mag ** 2).sum()


# ---- blocks ----------------------------------------------------------------
def test_every_block_renders_sane_audio():
    for name, fn in blocks.BLOCKS.items():
        for seed in range(5):
            y = fn(_rng(seed))
            assert y.ndim == 1 and y.dtype == np.float64, name
            assert np.all(np.isfinite(y)), name
            assert 0.05 <= len(y) / SR <= 4.0, (name, len(y) / SR)
            assert np.abs(y).max() > 0.05, name


def test_blocks_are_deterministic_per_seed_and_vary_across_seeds():
    for name, fn in blocks.BLOCKS.items():
        a, b, c = fn(_rng(3)), fn(_rng(3)), fn(_rng(4))
        assert np.array_equal(a, b), name
        assert len(a) != len(c) or not np.array_equal(a, c), name


def test_chatter_is_two_whistles_with_a_quiet_gap_between():
    for seed in range(5):
        y = blocks.chatter(_rng(seed))
        assert 800 <= _peak_hz(y) <= 1300, _peak_hz(y)
        assert _band_share(y, 3300, 4600) >= 0.05
        assert _band_share(y, 1700, 2900) <= 0.05


def test_boopbip_is_carried_by_the_low_boop():
    assert 430 <= _peak_hz(blocks.boopbip(_rng(1))) <= 760


def test_bell_rings_at_its_fundamental():
    y = blocks.bell(_rng(1, body=0))           # (the note itself, without the low second voice)
    assert abs(_peak_hz(y) - 2075) / 2075 < 0.02


def test_sweep_stays_out_of_the_painful_range():
    for seed in range(5):
        f, mag = _spectrum(blocks.sweep(_rng(seed)))
        assert mag[f > 2300].max() < mag.max() * 0.1   # -20 dB


def test_chat_syllable_accent_opens_rougher_then_settles():
    # An accent starts with faster, deeper flutter: its first 40 ms spread over a
    # wider band than a plain syllable's, while the settled tail does not.
    def spread(y):                       # bandwidth of the high whistle
        f, mag = _spectrum(y)
        keep = f > 2500
        f, p = f[keep], mag[keep] ** 2
        c = (f * p).sum() / p.sum()
        return np.sqrt((((f - c) ** 2) * p).sum() / p.sum())
    # (measured on the clean voice: life and grit add their own roughness on top)
    plain = blocks.chat_syl(_rng(2, life=0, grit=0), 180, (845, 840), (3900, 3850))
    acc = blocks.chat_syl(_rng(2, life=0, grit=0), 180, (845, 840), (3900, 3850), accent=True)
    assert len(plain) == len(acc)
    head, tail = slice(0, dsp.n(40)), slice(dsp.n(120), None)
    assert spread(acc[head]) > spread(plain[head]) * 1.2
    assert abs(spread(acc[tail]) - spread(plain[tail])) < spread(plain[tail]) * 0.05


# ---- moods -----------------------------------------------------------------
MOOD_NAMES = ("happy", "hello", "curious", "excited", "sad", "beatbox", "alert", "yes", "no",
              "whistle", "trot", "grumble", "babble", "scan",
              "angry", "bored", "worried", "amazed", "cheer", "play")


def test_all_planned_moods_exist():
    assert set(phrases.MOODS) == set(MOOD_NAMES)


def test_every_mood_is_safe_at_every_energy():
    for mood in MOOD_NAMES:
        for energy in (0.0, 0.5, 1.0):
            for seed in range(5):
                y = droid_voice.say(mood, seed, energy)
                assert np.all(np.isfinite(y)), (mood, energy, seed)
                assert abs(np.abs(y).max() - render.PEAK) < 0.01, (mood, energy, seed)


def test_every_mood_stays_a_sensible_length():
    for mood in MOOD_NAMES:
        for energy in (0.0, 0.5, 1.0):
            for seed in range(120):
                secs = len(droid_voice.say(mood, seed, energy)) / SR
                assert 0.15 <= secs <= 5.5, (mood, energy, seed, secs)


def test_say_is_deterministic_and_seeds_differ():
    for mood in MOOD_NAMES:
        a, b, c = droid_voice.say(mood, 7, 0.5), droid_voice.say(mood, 7, 0.5), droid_voice.say(mood, 8, 0.5)
        assert np.array_equal(a, b), mood
        assert len(a) != len(c) or not np.array_equal(a, c), mood


def test_unseeded_say_gives_new_utterances():
    a, b = droid_voice.say("happy"), droid_voice.say("happy")
    assert len(a) != len(b) or not np.array_equal(a, b)


def test_unknown_mood_names_the_valid_ones():
    try:
        droid_voice.say("nope")
    except ValueError as e:
        assert "happy" in str(e) and "nope" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_unknown_block_names_the_valid_ones():
    try:
        droid_voice.block("nope")
    except ValueError as e:
        assert "chatter" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_energy_is_clamped():
    assert np.array_equal(droid_voice.say("happy", 1, 99), droid_voice.say("happy", 1, 1.0))
    assert np.array_equal(droid_voice.say("happy", 1, -5), droid_voice.say("happy", 1, 0.0))


def test_energy_speeds_things_up():
    for seed in range(5):
        slow, fast = droid_voice.say("beatbox", seed, 0.0), droid_voice.say("beatbox", seed, 1.0)
        assert len(fast) < len(slow), seed


def test_alert_is_short():
    for seed in range(8):
        assert len(droid_voice.say("alert", seed)) / SR < 0.8


def test_sad_is_darker_than_excited():
    sad = np.mean([_centroid(droid_voice.say("sad", s)) for s in range(6)])
    exc = np.mean([_centroid(droid_voice.say("excited", s)) for s in range(6)])
    assert sad < exc, (sad, exc)


def test_yes_rises_and_no_falls():
    for seed in range(5):
        for mood, sign in (("yes", 1), ("no", -1)):
            y = droid_voice.say(mood, seed, character={"body": 0.0})      # the whistles alone
            body = y[np.abs(y) > 0.02 * np.abs(y).max()]
            half = len(body) // 2
            first, second = _peak_hz(body[:half]), _peak_hz(body[half:])
            assert sign * (second - first) > 0, (mood, seed, first, second)


def test_neutral_energy_does_not_transpose_and_extremes_do():
    for mood in MOOD_NAMES:
        v = _rng(3)
        raw = phrases.MOODS[mood](v, 0.5)
        assert np.array_equal(droid_voice.say(mood, 3, 0.5), render.finish(raw, v.warmth, v.room)), mood
    tone_ = dsp.tone(_rng(1, life=0, grit=0), [(0, 1000.0), (1, 1000.0)], 300)
    up, down = render.transpose(tone_, 1.5), render.transpose(tone_, -1.5)
    assert abs(_peak_hz(up) / 1000.0 - 2 ** (1.5 / 12)) < 0.01
    assert abs(_peak_hz(down) / 1000.0 - 2 ** (-1.5 / 12)) < 0.01


def test_energy_accepts_numeric_strings_and_survives_nan():
    assert np.array_equal(droid_voice.say("yes", 1, "0.5"), droid_voice.say("yes", 1, 0.5))
    assert np.array_equal(droid_voice.say("yes", 1, float("nan")), droid_voice.say("yes", 1, 0.5))


def test_two_note_glide_run_still_climbs():
    y = blocks.glide_run(_rng(1), 2)
    half = len(y) // 2
    assert _peak_hz(y[:half]) < _peak_hz(y[half:])


# ---- character -------------------------------------------------------------
CLEAN = dict(life=0, grit=0, legato=0, warmth=0, room=0)


def _wobble_cents(y):
    """How much the pitch of a steady note wanders, in cents."""
    half = len(y) // 2
    seg = y[half - 4096:half + 4096]
    f, mag = _spectrum(seg)
    p = mag ** 2
    c = (f * p).sum() / p.sum()
    return 1200.0 * np.sqrt((((f - c) ** 2) * p).sum() / p.sum()) / c


NO_RING = ("sad", "alert", "yes", "no", "babble", "grumble", "angry", "bored", "worried", "amazed", "cheer", "play")


def test_character_knobs_change_the_sound_but_not_what_is_said():
    for mood in MOOD_NAMES:
        base = droid_voice.say(mood, 5)
        for knob, value in (("life", 0.0), ("grit", 0.0), ("warmth", 0.0), ("legato", 0.0),
                            ("grit", 2.0), ("life", 2.0), ("legato", 2.0)):
            other = droid_voice.say(mood, 5, character={knob: value})
            assert len(other) == len(base), (mood, knob)        # same phrase, same timing
            if not (knob == "legato" and mood in NO_RING):   # those have no ring-over
                assert not np.array_equal(other, base), (mood, knob)
        dry = droid_voice.say(mood, 5, character={"room": 0.0})
        assert len(base) > len(dry), mood                       # a room only adds a tail


def test_no_knob_moves_when_things_start():
    def onsets(y):                              # where the sound comes back after a quiet moment
        loud = np.abs(y).reshape(-1)[:len(y) // 441 * 441].reshape(-1, 441).max(1) > 0.06
        return [i for i in range(1, len(loud)) if loud[i] and not loud[i - 1:i].any() and not loud[max(0, i - 4):i].any()]
    for name in ("boopbip", "chirp", "glide"):
        clean = dict(life=0, grit=0, warmth=0)
        a = onsets(droid_voice.block(name, 3, dict(clean, legato=0.0)))
        b = onsets(droid_voice.block(name, 3, dict(clean, legato=1.0)))
        assert len(a) >= 2 and a[0] == b[0], (name, a, b)
        assert len(droid_voice.block(name, 3, dict(clean, legato=0.0))) == len(droid_voice.block(name, 3, dict(clean, legato=2.0))), name
    for name in droid_voice.BLOCKS:
        lengths = {len(droid_voice.block(name, 2, {"legato": x})) for x in (0.0, 0.5, 1.0, 2.0)}
        assert len(lengths) == 1, (name, lengths)


def test_voice_can_be_copied_and_refuses_non_numbers():
    import copy
    assert copy.copy(dsp.Voice(1)).life == 1.0
    try:
        dsp.Voice(1, life="abc")
    except ValueError as e:
        assert "life" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_same_character_is_deterministic():
    c = {"life": 1.3, "grit": 0.7, "room": 0.4}
    assert np.array_equal(droid_voice.say("happy", 2, character=c), droid_voice.say("happy", 2, character=c))


def test_clean_voice_is_a_steady_pure_note_and_life_makes_it_wander():
    pts = [(0, 1000.0), (1, 1000.0)]
    clean = dsp.tone(_rng(1, **CLEAN), pts, 500, h=(1.0,))
    alive = dsp.tone(_rng(1, grit=0), pts, 500, h=(1.0,))
    assert _band_share(clean, 950, 1050) > 0.999
    assert _wobble_cents(alive) > _wobble_cents(clean) * 1.5
    flat = np.abs(clean[dsp.n(100):dsp.n(400)]).reshape(-1, 441).max(1)
    moving = np.abs(alive[dsp.n(100):dsp.n(400)]).reshape(-1, 441).max(1)
    assert flat.std() / flat.mean() < 0.01 < 0.05 < moving.std() / moving.mean()


def test_grit_grows_overtones_and_flutter():
    def above_6k(grit):
        return np.mean([_band_share(blocks.chatter(_rng(s, grit=grit, air=0), 8), 6000, 20000) for s in range(4)])
    assert above_6k(0.0) < 1e-6 < above_6k(1.0) < above_6k(2.0)


def test_overtones_follow_loudness():
    t = np.arange(SR // 5) / SR
    note = np.sin(2 * np.pi * 800 * t)
    quiet, loud = dsp.saturate(0.05 * note, 2.0), dsp.saturate(note, 2.0)
    assert _band_share(quiet, 2000, 20000) < 1e-4 < 1e-2 < _band_share(loud, 2000, 20000)
    assert abs(np.abs(loud).max() - 1.0) < 0.1
    assert np.array_equal(dsp.saturate(note, 0.0), note)
    lopsided = dsp.saturate(note, 2.0, bias=0.3)
    assert np.all(np.isfinite(lopsided)) and abs(lopsided.mean()) < 0.02


def test_legato_lets_notes_ring_into_the_gap():
    def gap_level(legato):                      # quietest 20 ms inside a run of glide notes
        y = blocks.glide_run(_rng(4, legato=legato, life=0, grit=0), 5)
        body = np.abs(y[dsp.n(60):len(y) - dsp.n(120)])
        k = dsp.n(20)
        return min(body[i:i + k].max() for i in range(0, len(body) - k, k // 2))
    assert gap_level(0.0) < 1e-6 < gap_level(1.5)


def test_warmth_darkens_and_room_adds_a_tail():
    for mood in ("happy", "hello"):
        bright = _centroid(droid_voice.say(mood, 1, character={"warmth": 0}))
        warm = _centroid(droid_voice.say(mood, 1, character={"warmth": 2}))
        assert warm < bright, mood
    dry, wet = droid_voice.say("yes", 1, character={"room": 0}), droid_voice.say("yes", 1, character={"room": 1})
    assert len(wet) > len(dry)
    assert abs(np.abs(wet).max() - render.PEAK) < 0.01


def test_knobs_are_clamped_and_unknown_ones_refused():
    v = dsp.Voice(1, life=99, grit=-3, room=float("nan"), warmth=None)
    assert (v.life, v.grit, v.room, v.warmth) == (2.0, 0.0, dsp.KNOBS["room"][0], dsp.KNOBS["warmth"][0])
    assert set(v.character()) == set(dsp.KNOBS)
    try:
        droid_voice.say("happy", 1, character={"sparkle": 1})
    except ValueError as e:
        assert "sparkle" in str(e) and "grit" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_line_overlaps_notes():
    line = dsp.Line().add(np.ones(1000), advance_ms=10).add(np.ones(1000))
    y = line.out()
    step = dsp.n(10)
    assert len(y) == step + 1000 and y[step - 1] == 1.0 and y[step] == 2.0 and y[-1] == 1.0


def test_block_takes_a_character():
    a, b = droid_voice.block("bell", 1), droid_voice.block("bell", 1, character=CLEAN)
    assert len(a) > len(b) and not np.array_equal(a[:len(b)], b)     # (the clean voice has no room tail)


# ---- rendering -------------------------------------------------------------
def test_finish_normalises_and_pads():
    y = render.finish(np.sin(np.linspace(0, 900, SR // 2)) * 3.0)
    assert abs(np.abs(y).max() - 0.708) < 0.01
    assert y[0] == 0.0 and y[-1] == 0.0
    assert len(y) > SR // 2


def test_finish_survives_silence():
    y = render.finish(np.zeros(1000))
    assert np.all(np.isfinite(y)) and np.abs(y).max() == 0.0


def test_wav_is_mono_16bit_44100():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.wav")
        y = droid_voice.say("hello", 1)
        render.write_wav(p, y)
        with wave.open(p, "rb") as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 44100)
            assert w.getnframes() == len(y)


def test_render_is_at_least_50x_real_time():
    # A laptop budget. On the robot use `cli.py --bench` instead.
    if platform.machine().lower().startswith(("arm", "aarch")) and sys.platform != "darwin":
        print("    (skipped on ARM Linux)")
        return
    droid_voice.say("happy", 0)  # warm-up
    audio = 0.0
    t0 = time.perf_counter()
    for mood in MOOD_NAMES:
        for seed in range(4):
            audio += len(droid_voice.say(mood, seed)) / SR
    wall = time.perf_counter() - t0
    assert audio / wall >= 50, f"only {audio / wall:.0f}x real time"


# ---- the second batch of sounds (tune, arch, hoot, ping, gallop, purr, babble, stairs, scanner) ----
def test_low_voice_sounds_sit_low_and_whistles_sit_high():
    for seed in range(5):
        assert 380 <= _peak_hz(blocks.hoot(_rng(seed, life=0, grit=0))) <= 480
        assert 330 <= _peak_hz(blocks.ping(_rng(seed, life=0, grit=0))) <= 720
        assert 330 <= _peak_hz(blocks.gallop(_rng(seed))) <= 640
        assert 1300 <= _peak_hz(blocks.tune(_rng(seed, body=0))) <= 2800       # (without the low second voice)
        assert 1200 <= _peak_hz(blocks.arch(_rng(seed), hum=False)) <= 3300


def test_buzz_voice_is_a_stack_of_overtones_in_two_bands():
    for seed in range(5):
        y = blocks.babble(_rng(seed))
        assert _band_share(y, 600, 1700) >= 0.4
        assert _band_share(y, 3000, 4500) >= 0.03
        assert _band_share(y, 2000, 2800) <= 0.05
        assert 700 <= _peak_hz(blocks.purr(_rng(seed))) <= 1650


def test_stairs_climb():
    y = blocks.stairs(_rng(1, life=0, grit=0))
    third = len(y) // 3
    def lowest(seg):                               # the note itself, not its octave
        f, mag = _spectrum(seg)
        keep = f < 1900
        return f[keep][mag[keep].argmax()]
    peaks = [lowest(y[i * third:(i + 1) * third]) for i in range(3)]
    assert peaks[0] < peaks[1] < peaks[2], peaks


def test_scanner_lives_in_its_band_and_buzzes_at_70_hz():
    y = blocks.scanner(_rng(1))
    assert _band_share(y, 900, 8000) >= 0.99
    assert _band_share(y, 3000, 4600) >= 0.4
    e = np.abs(y[SR // 2:SR * 3]) ** 2
    spec = np.abs(np.fft.rfft((e - e.mean()) * np.hanning(len(e))))
    f = np.fft.rfftfreq(len(e), 1.0 / SR)
    keep = (f > 30) & (f < 200)
    assert abs(f[keep][spec[keep].argmax()] - 70.0) < 3.0


def test_scanner_loop_is_seamless_and_has_no_padding():
    y = droid_voice.scanner_loop(2.0, seed=1)
    assert len(y) == 2 * SR
    assert abs(np.abs(y).max() - render.PEAK) < 0.01
    assert np.abs(y[:50]).max() > 0.001 and np.abs(y[-50:]).max() > 0.001      # no fade, no silence
    # the step across the loop point is no bigger than the steps anywhere else
    twice = np.concatenate([y, y])
    steps = np.abs(np.diff(twice))
    assert steps[len(y) - 1] <= steps.max()
    seam = twice[len(y) - 2205:len(y) + 2205]
    inside = y[SR:SR + 4410]
    assert np.abs(np.diff(seam)).max() <= np.abs(np.diff(y)).max() * 1.01
    assert 0.3 < np.sqrt((seam ** 2).mean()) / np.sqrt((inside ** 2).mean()) < 3.0
    assert np.array_equal(y, droid_voice.scanner_loop(2.0, seed=1))


def test_new_sounds_keep_their_length_whatever_the_knobs_say():
    for name in list(droid_voice.BLOCKS)[8:]:
        lengths = {len(droid_voice.block(name, 4, {k: x})) for k in ("life", "grit", "legato", "warmth", "body", "air")
                   for x in (0.0, 1.0, 2.0)}
        assert len(lengths) == 1, (name, lengths)


# ---- the third batch: the two-tone (FM) voice and the low second voice ----
def test_body_knob_adds_the_low_second_voice_and_nothing_else():
    thin = blocks.tune(_rng(3, body=0.0))
    full = blocks.tune(_rng(3, body=1.0))
    assert len(thin) == len(full)
    assert _band_share(full, 150, 400) > 0.1 and _band_share(thin, 150, 400) < 0.01
    f, a = _spectrum(thin)
    _, b = _spectrum(full)
    high = f > 1000                                  # the whistles themselves are untouched
    assert np.allclose(a[high], b[high], rtol=0.05, atol=a.max() * 0.01)


def test_fm_note_spreads_with_its_index():
    def spread(index):
        y = dsp.fm(_rng(1, life=0, grit=1), [(0.0, 2000.0), (1.0, 2000.0)], 200, 150.0, index, ratio=False)
        f, mag = _spectrum(y)
        p = mag ** 2
        c = (f * p).sum() / p.sum()
        return np.sqrt((((f - c) ** 2) * p).sum() / p.sum())
    assert spread(0.1) < 80 < spread(2.0) < spread(6.0)
    assert 500 < spread(6.0) < 1100                  # a band about 1.2-3 kHz wide


def test_burr_is_a_block_between_1_and_3_khz():
    for seed in range(5):
        assert _band_share(blocks._burr_block(_rng(seed, air=0), 110.0), 1000, 3300) > 0.9    # (without its shimmer)


def test_new_figures_move_the_way_they_should():
    def centroid_halves(y):
        return _centroid(y[:len(y) // 2]), _centroid(y[len(y) // 2:])
    for seed in range(4):
        a, b = centroid_halves(blocks.moan(_rng(seed, body=0)))
        assert b < a                                 # sinks
        y = blocks.tumble(_rng(seed, body=0))
        a, b = centroid_halves(y[len(y) // 3:])
        assert b < a                                 # tumbles down
        y = blocks.wow(_rng(seed))
        third = len(y) // 3
        assert _centroid(y[third:2 * third]) > 2.0 * _centroid(y[:third // 2])     # climbs to the middle
        assert 200 <= _peak_hz(blocks.rattle(_rng(seed))) <= 420
        assert _peak_hz(blocks.ticks(_rng(seed))) <= 1000


def test_air_knob_adds_only_the_shimmer_up_high():
    for name in ("burr", "arch"):
        dull = droid_voice.block(name, 2, {"air": 0.0, "warmth": 0.0})
        airy = droid_voice.block(name, 2, {"air": 1.0, "warmth": 0.0})
        assert len(dull) == len(airy), name
        assert _band_share(airy, 7000, 12000) > 4 * _band_share(dull, 7000, 12000), name
    y = blocks._burr_block(_rng(1, warmth=0), 110.0)
    assert 0.05 < _band_share(y, 8000, 10500) < 0.3          # ends up about -12 dB under the block once warmed


# ---- the composer: lively phrases for every robot state ----
def test_every_state_names_only_known_gestures():
    compose = sys.modules["droid_voice.compose"]          # (the module; droid_voice.compose is its function)
    assert len(compose.STATES) >= 50
    for name, s in compose.STATES.items():
        for role in ("opens", "body", "ends"):
            assert s[role] and set(s[role]) <= set(compose.GESTURES), (name, role)


def test_every_state_is_safe_short_and_repeatable():
    for state in droid_voice.STATES:
        for energy in (0.0, 0.5, 1.0):
            for seed in range(6):
                y = droid_voice.express(state, seed, energy)
                assert np.all(np.isfinite(y)), (state, energy, seed)
                assert abs(np.abs(y).max() - render.PEAK) < 0.01, (state, energy, seed)
                assert 0.3 <= len(y) / SR <= 6.0, (state, energy, seed, len(y) / SR)
        assert np.array_equal(droid_voice.express(state, 3), droid_voice.express(state, 3)), state
        assert not np.array_equal(droid_voice.express(state, 3), droid_voice.express(state, 4)), state


def test_states_keep_their_timing_whatever_the_knobs_say():
    for state in list(droid_voice.STATES)[::6]:
        lengths = {len(droid_voice.express(state, 2, 0.5, {k: x})) for k in ("life", "grit", "legato", "warmth", "body", "air")
                   for x in (0.0, 2.0)}
        assert len(lengths) == 1, (state, lengths)


def test_say_also_speaks_states_and_refuses_unknown_names():
    assert np.array_equal(droid_voice.say("greet", 2), droid_voice.express("greet", 2))
    for fn in (droid_voice.say, droid_voice.express):
        try:
            fn("no-such-thing", 1)
        except ValueError as e:
            assert "no-such-thing" in str(e)
        else:
            raise AssertionError("expected a ValueError")


# ---- scores and the walking sound ----
def test_every_score_plays_and_is_repeatable():
    names = list(droid_voice.scores())
    assert len(names) >= 40
    for name in names:
        y = droid_voice.exact(name)
        assert np.all(np.isfinite(y)) and abs(np.abs(y).max() - render.PEAK) < 0.01, name
        assert 0.3 <= len(y) / SR <= 7.0, name
    assert np.array_equal(droid_voice.exact(names[0]), droid_voice.exact(names[0]))
    try:
        droid_voice.exact("no-such-score")
    except ValueError as e:
        assert "no-such-score" in str(e)
    else:
        raise AssertionError("expected a ValueError")


def test_scores_hold_numbers_only():
    import json
    with open(sys.modules["droid_voice.exact"].SCORES_FILE) as f:
        table = json.load(f)
    for name, score in table.items():
        assert set(score) == {"seed", "seconds", "events"}, name
        for e in score["events"]:
            assert e["kind"] in ("pure", "chatter", "block") and 0 <= e["level"] <= 1, name


def test_walk_whines_at_668_hz_and_loops():
    walk = sys.modules["droid_voice.walk"]
    y = walk.steps(_rng(1, air=0), 4, with_bed=False)
    assert abs(_peak_hz(y) - 680) < 45, _peak_hz(y)              # 668 Hz and the other foot 4 % higher
    assert _band_share(y, 500, 2500) > 0.8
    bright = walk.steps(_rng(1), 4, with_bed=False)
    assert _band_share(bright, 2600, 10000) > 3 * _band_share(y, 2600, 10000)     # the bright accent
    loop = droid_voice.walk_loop(300, 2, seed=1)
    assert len(loop) == round(4 * 0.3 * SR)
    assert abs(np.abs(loop).max() - render.PEAK) < 0.01
    assert np.array_equal(loop, droid_voice.walk_loop(300, 2, seed=1))
    fast, slow = droid_voice.walk_loop(250, 2, seed=1), droid_voice.walk_loop(450, 2, seed=1)
    assert 1.0 < _peak_hz(fast) / _peak_hz(slow) < 1.12            # faster = closer together, hardly higher
    step = droid_voice.walk_step(1, seed=3)
    assert 0.2 < len(step) / SR < 0.6
    # the motor bed fills the gaps between steps
    def quietest(y):
        r = np.sqrt((y[:len(y) // 441 * 441].reshape(-1, 441) ** 2).mean(1))
        return np.percentile(r, 10) / r.max()
    assert quietest(walk.steps(_rng(2), 6)) > 0.08 > quietest(walk.steps(_rng(2), 6, with_bed=False))


def test_turning_is_one_continuous_whine_at_the_resting_pitch():
    walk = sys.modules["droid_voice.walk"]
    y = walk.turn(_rng(1), 2.0)
    assert abs(_peak_hz(y[SR // 4:-SR // 4]) - 600) < 60 or abs(_peak_hz(y[SR // 4:-SR // 4]) - 990) < 60
    r = np.sqrt((y[SR // 4:-SR // 4][:66150 // 441 * 441].reshape(-1, 441) ** 2).mean(1))
    assert r.min() > 0.12 * r.max()                                     # never falls silent
    loop = droid_voice.turn_loop(2.0, seed=1)
    assert len(loop) == 2 * SR and abs(np.abs(loop).max() - render.PEAK) < 0.01
    hum = droid_voice.motor_bed_loop(2.0, seed=1)
    assert len(hum) == 2 * SR and 0.1 < np.abs(hum).max() < 0.3


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\nAll {len(tests)} droid_voice tests passed.")
