#!/usr/bin/env python3
"""
cli.py - generate new droid-language sounds (made for the Open Duck Mini).

Runs on a laptop (numpy only). Every sound is synthesized from scratch; nothing
is sampled. Output is mono 16-bit 44.1 kHz WAV, the format the robot's `Sounds`
class already plays.

    python3 cli.py --all                          # starter set of everything
    python3 cli.py --mood happy --count 5 --play  # five new happy utterances
    python3 cli.py --mood curious --energy 0.8 --seed 12
    python3 cli.py --state excited --count 5 --play  # lively phrases for a robot state (the composer)
    python3 cli.py --library                      # 5 takes of every state, one folder each
    python3 cli.py --exact all                    # every written-down phrase (score)
    python3 cli.py --walk                         # the walking sound: loops and single steps
    python3 cli.py --samples                      # everything, sorted into folders under samples/
    python3 cli.py --block chatter --play         # audition one building block
    python3 cli.py --mood happy --grit 1.5 --room 0.3   # change the voice's character
    python3 cli.py --ui                           # sliders and a play button in the browser
    python3 cli.py --list
    python3 cli.py --bench                        # render speed (run this on a Pi too)

File names carry the mood, energy and seed, so any file can be regenerated
exactly: happy_e050_s3.wav == --mood happy --energy 0.5 --seed 3. A character
that differs from the built-in voice is added as a tag, e.g. _L100G150T100W100R030B100A100
(life, grit, legato = "tied", warmth, room, body, air; in hundredths).

If character.json exists next to this file (the UI's "save as my voice" writes
it), its knob values are the starting point; --life/--grit/... override them.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)            # the droid_voice package sits next to this file

import droid_voice as dv  # noqa: E402

DEFAULT_OUT = os.path.join(HERE, "samples")       # git-ignored: everybody renders their own
# the saved voice; DROID_VOICE_CHARACTER points somewhere else (the tests use that)
CHARACTER_FILE = os.environ.get("DROID_VOICE_CHARACTER") or os.path.join(HERE, "character.json")
STARTER_PER_MOOD = 3
_TAG_LETTERS = {"life": "L", "grit": "G", "legato": "T", "warmth": "W", "room": "R", "body": "B", "air": "A"}


def builtin_character():
    return {name: spec[0] for name, spec in dv.KNOBS.items()}


def clean_character(values):
    """Any mapping -> a full, clamped character (unknown keys dropped, bad values
    replaced by the built-in ones), rounded to the two digits a file name carries."""
    out = builtin_character()
    for name, (default, lo, hi, _) in dv.KNOBS.items():
        try:
            x = float(values.get(name, default))
        except (TypeError, ValueError, AttributeError):
            continue
        if x == x:
            out[name] = round(min(hi, max(lo, x)) * 100) / 100
    return out


def saved_character(path=None):
    """The voice saved from the UI, or the built-in one if there is none."""
    try:
        with open(path or CHARACTER_FILE) as f:
            return clean_character(json.load(f))
    except (OSError, ValueError):
        return builtin_character()


def save_character(character, path=None):
    with open(path or CHARACTER_FILE, "w") as f:
        json.dump(clean_character(character), f, indent=2)
        f.write("\n")


def character_tag(character):
    """'' for the built-in voice, otherwise e.g. '_L100G150T100W100R030B100A100'."""
    c = clean_character(character)
    if c == builtin_character():
        return ""
    return "_" + "".join(f"{_TAG_LETTERS[k]}{round(c[k] * 100):03d}" for k in dv.KNOBS)


def energy_tag(energy):
    return f"e{round(energy * 100):03d}"


def file_name(kind, name, seed, energy, character):
    """The file name that says how to make the file again."""
    if kind == "block":
        return f"block_{name}_s{seed}{character_tag(character)}.wav"
    if kind == "state":
        return f"state_{name}_{energy_tag(energy)}_s{seed}{character_tag(character)}.wav"
    return f"{name}_{energy_tag(energy)}_s{seed}{character_tag(character)}.wav"


def _fail(message):
    print(f"error: {message}", file=sys.stderr)
    sys.exit(2)


def _play(path):
    player = shutil.which("afplay") or shutil.which("aplay")
    if not player:
        print("  (not played: no afplay/aplay on this machine)")
        return
    subprocess.run([player, path], check=False)


def _write(out_dir, name, audio, play):
    path = os.path.join(out_dir, name)
    dv.write_wav(path, audio)
    print(f"{name}  {len(audio) / dv.SR:.2f}s")
    if play:
        _play(path)


MAX_COUNT = 1000


def _exact(folder, names, character, play=False):
    os.makedirs(folder, exist_ok=True)
    for name in names:
        _write(folder, f"exact_{name}{character_tag(character)}.wav", dv.exact(name, character), play)


def _walk(folder, seed, character, play=False):
    from droid_voice.walk import PACES, turn_step
    os.makedirs(folder, exist_ok=True)
    tag = character_tag(character)
    for name, ms in PACES:
        _write(folder, f"walk_loop_{name}_{round(ms)}ms_s{seed}{tag}.wav", dv.walk_loop(ms, 4, seed, character), play)
    _write(folder, f"turn_loop_s{seed}{tag}.wav", dv.turn_loop(4.0, seed, character), play)
    for take in range(1, 4):
        for side, label in ((0, "left"), (1, "right")):
            v = dv.Voice(seed * 100 + 50 + take * 2 + side, **character)
            _write(folder, f"turn_step_{label}_{take}{tag}.wav", dv.finish(turn_step(v, side=side), v.warmth, 0.0), False)
    for take in range(1, 4):
        for side, label in ((0, "left"), (1, "right")):
            _write(folder, f"walk_step_{label}_{take}{tag}.wav", dv.walk_step(side, seed * 100 + take * 2 + side, character=character), False)


def _samples(out, character):
    """The whole sample tree, the same every time (fixed seeds)."""
    energy = 0.5
    for mood in dv.MOODS:
        folder = os.path.join(out, "phrases", mood)
        os.makedirs(folder, exist_ok=True)
        for seed in range(1, 5):
            _write(folder, file_name("mood", mood, seed, energy, character), dv.say(mood, seed, energy, character), False)
    folder = os.path.join(out, "single_sounds")
    os.makedirs(folder, exist_ok=True)
    for name in dv.BLOCKS:
        if name not in ("scanner", "walk", "turn"):
            for seed in (1, 2):
                _write(folder, file_name("block", name, seed, energy, character), dv.block(name, seed, character), False)
    folder = os.path.join(out, "scanner")
    os.makedirs(folder, exist_ok=True)
    _write(folder, file_name("block", "scanner", 1, energy, character), dv.block("scanner", 1, character), False)
    _write(folder, f"scanner_loop_6s_s1{character_tag(character)}.wav", dv.scanner_loop(6.0, 1, character), False)
    for state in dv.STATES:
        folder = os.path.join(out, "library", state)
        os.makedirs(folder, exist_ok=True)
        for seed in range(1, 6):
            _write(folder, file_name("state", state, seed, energy, character), dv.express(state, seed, energy, character), False)
    _exact(os.path.join(out, "exact"), list(dv.scores()), character)
    _walk(os.path.join(out, "walk"), 1, character)


def _seeds(first, count):
    """`count` distinct seeds: counting up from `first`, or fresh random ones."""
    if first is not None:
        return [first + i for i in range(count)]
    return random.sample(range(1, 1_000_000), count)


def _bench():
    dv.say("happy", 0)   # warm-up
    total_audio = total_wall = 0.0
    for mood in dv.MOODS:
        audio = 0.0
        t0 = time.perf_counter()
        for seed in range(10):
            audio += len(dv.say(mood, seed)) / dv.SR
        wall = time.perf_counter() - t0
        total_audio += audio
        total_wall += wall
        print(f"{mood:8s} {audio / 10:5.2f}s audio in {wall / 10 * 1000:6.1f} ms  ->  {audio / wall:5.0f}x real time")
    print(f"{'overall':8s} {total_audio / total_wall:.0f}x real time")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate droid-language sounds (WAV).",
                                 epilog="Moods: " + ", ".join(dv.MOODS) + ". Blocks: " + ", ".join(dv.BLOCKS) + ".")
    ap.add_argument("--mood", help="render whole utterances in this mood")
    ap.add_argument("--state", help="render lively phrases for a robot state (see --list)")
    ap.add_argument("--library", action="store_true",
                    help="the whole library: 5 takes (or --count) of every state, one folder per state")
    ap.add_argument("--block", help="render one building block on its own")
    ap.add_argument("--exact", metavar="NAME", help="play a written-down phrase (a score); 'all' for every score")
    ap.add_argument("--walk", action="store_true", help="walking and turning: walk loops at four paces, single steps and a turning loop")
    ap.add_argument("--walk-loop", type=float, default=None, metavar="STEP_MS",
                    help="one seamless walking loop at this pace (150..800 ms per step)")
    ap.add_argument("--samples", action="store_true",
                    help="everything: phrases, single sounds, scanner, the state library, scores and the walk, sorted into folders")
    ap.add_argument("--all", action="store_true", help=f"starter set: {STARTER_PER_MOOD} of every mood + every block (seeds 1.. unless --seed; ignores --count)")
    ap.add_argument("--count", type=int, default=1, help="how many utterances (default 1)")
    ap.add_argument("--seed", type=int, default=None, help="first seed (default: random; shown in the file name)")
    ap.add_argument("--energy", type=float, default=0.5, help="0 calm .. 1 lively (default 0.5 = neutral; moods only)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output folder (default: samples/ next to this file)")
    ap.add_argument("--scanner-loop", type=float, default=None, metavar="SECONDS",
                    help="write the scanner-lamp hum as a seamless loop of this length (1..60 s)")
    ap.add_argument("--play", action="store_true", help="play each sound after writing it")
    ap.add_argument("--list", action="store_true", help="list moods and blocks")
    ap.add_argument("--bench", action="store_true", help="measure render speed")
    ap.add_argument("--ui", action="store_true", help="open the browser UI (sliders, play, keep)")
    for knob, (default, lo, hi, what) in dv.KNOBS.items():
        ap.add_argument(f"--{knob}", type=float, default=None, metavar="X",
                        help=f"character: {what} ({lo:g}..{hi:g}, built-in {default:g})")
    a = ap.parse_args(argv)

    if a.ui:
        sys.path.insert(0, HERE)
        import ui
        ui.serve()
        return

    if a.list:
        print("moods:  " + ", ".join(dv.MOODS))
        print("states: " + ", ".join(dv.STATES))
        print("scores: " + (", ".join(dv.scores()) or "(none)"))
        print("blocks: " + ", ".join(dv.BLOCKS))
        return
    if a.bench:
        _bench()
        return
    if a.scanner_loop is not None and not 1.0 <= a.scanner_loop <= 60.0:      # (also catches NaN)
        _fail("--scanner-loop must be between 1 and 60 seconds")
    if a.walk_loop is not None and not 150.0 <= a.walk_loop <= 800.0:       # (also catches NaN)
        _fail("--walk-loop must be between 150 and 800 ms per step")
    if a.exact and a.exact != "all" and a.exact not in dv.scores():
        _fail(f"unknown score '{a.exact}' - choose 'all' or one of: {', '.join(dv.scores())}")
    if not (a.mood or a.state or a.library or a.block or a.all or a.exact or a.walk or a.samples
            or a.walk_loop is not None or a.scanner_loop is not None):
        _fail("nothing to do - give --mood NAME, --state NAME, --library, --block NAME, --exact NAME, --walk, "
              "--samples, --all, --walk-loop MS or --scanner-loop SECONDS (see --list)")
    if a.state and a.state not in dv.STATES:
        _fail(f"unknown state '{a.state}' - choose one of: {', '.join(dv.STATES)}")
    if a.mood and a.mood not in dv.MOODS:
        _fail(f"unknown mood '{a.mood}' - choose one of: {', '.join(dv.MOODS)}")
    if a.block and a.block not in dv.BLOCKS:
        _fail(f"unknown block '{a.block}' - choose one of: {', '.join(dv.BLOCKS)}")
    if sum(bool(x) for x in (a.mood, a.state, a.library, a.block, a.all, a.exact, a.walk, a.samples)) > 1:
        _fail("give only one of --mood, --state, --library, --block, --exact, --walk, --samples, --all")
    if not 1 <= a.count <= MAX_COUNT:
        _fail(f"--count must be between 1 and {MAX_COUNT}")
    if a.seed is not None and a.seed < 0:
        _fail("--seed must be 0 or greater")
    if a.energy != a.energy:
        _fail("--energy must be a number between 0 and 1")

    # Quantise to the two digits the file name carries, so the name reproduces the file.
    energy = round(min(1.0, max(0.0, a.energy)) * 100) / 100
    character = saved_character()
    for knob in dv.KNOBS:
        x = getattr(a, knob)
        if x is not None:
            if x != x:
                _fail(f"--{knob} must be a number")
            character[knob] = x
    character = clean_character(character)
    if character != builtin_character():
        print("character: " + "  ".join(f"{k} {x:g}" for k, x in character.items()))
    try:
        os.makedirs(a.out, exist_ok=True)
    except OSError as e:
        _fail(f"cannot use output folder '{a.out}': {e.strerror}")

    if a.all:       # fixed seeds (1.. unless --seed) so the starter set is the same every time
        first = a.seed if a.seed is not None else 1
        for mood in dv.MOODS:
            for seed in _seeds(first, STARTER_PER_MOOD):
                _write(a.out, file_name("mood", mood, seed, energy, character),
                       dv.say(mood, seed, energy, character), a.play)
        for name in dv.BLOCKS:
            _write(a.out, file_name("block", name, first, energy, character), dv.block(name, first, character), a.play)
    if a.mood:
        for seed in _seeds(a.seed, a.count):
            _write(a.out, file_name("mood", a.mood, seed, energy, character),
                   dv.say(a.mood, seed, energy, character), a.play)
    if a.state:
        for seed in _seeds(a.seed, a.count):
            _write(a.out, file_name("state", a.state, seed, energy, character),
                   dv.express(a.state, seed, energy, character), a.play)
    if a.library:   # fixed seeds, so the library is the same every time
        first = a.seed if a.seed is not None else 1
        for state in dv.STATES:
            folder = os.path.join(a.out, "library", state)
            os.makedirs(folder, exist_ok=True)
            for seed in _seeds(first, a.count if a.count > 1 else 5):
                _write(folder, file_name("state", state, seed, energy, character),
                       dv.express(state, seed, energy, character), a.play)
    if a.block:
        for seed in _seeds(a.seed, a.count):
            _write(a.out, file_name("block", a.block, seed, energy, character), dv.block(a.block, seed, character), a.play)
    if a.exact:
        _exact(os.path.join(a.out, "exact") if a.exact == "all" else a.out,
               list(dv.scores()) if a.exact == "all" else [a.exact], character, a.play)
    if a.walk:
        _walk(os.path.join(a.out, "walk"), a.seed if a.seed is not None else 1, character, a.play)
    if a.walk_loop is not None:
        seed = a.seed if a.seed is not None else 1
        ms = round(a.walk_loop)
        _write(a.out, f"walk_loop_{ms}ms_s{seed}{character_tag(character)}.wav", dv.walk_loop(ms, 4, seed, character), a.play)
    if a.samples:
        _samples(a.out, character)
    if a.scanner_loop is not None:
        seed = a.seed if a.seed is not None else 1
        secs = round(a.scanner_loop * 10) / 10
        name = f"scanner_loop_{secs:g}s_s{seed}{character_tag(character)}.wav"
        _write(a.out, name, dv.scanner_loop(secs, seed, character), a.play)
    print(f"-> {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
