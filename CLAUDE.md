# CLAUDE.md

Everything a new session needs to continue this project without the chat it
came from. Read it fully before changing any sound.

## What this is

`droid-voice` is a synthesizer that gives a small robot (the Open Duck Mini, a
BDX-style walking duck) its own droid "language": chatter, whistles, beatbox
boops, chirps, bell calls, purrs, hoots, sung notes and a scanner-lamp hum. Every utterance
is generated from a mood name and a seed, so the robot never repeats itself but
always sounds like the same creature.

- **Stage 1 (done, this repo):** a tool on a laptop that writes new sounds as
  WAV files, with a command line (`cli.py`) and a local browser UI (`ui.py`).
- **Stage 2 (not started):** the same synthesis code runs on the robot and
  speaks in reaction to movement and emotes. See "Open items".

History: the code was written inside the Open Duck Mini runtime repository (a
private working copy, branch `feature/droid-voice`) and moved here on
2026-11-25 as a fresh repository with no imported history. `docs/design.md` is
the original design document with its addenda; its paths still describe the old
layout (a note at its top says so).

## Hard rules

1. **No audio in this repository, ever - neither reference recordings nor
   rendered WAVs.** (Policy since 2026-11-26, the owner's decision after legal
   advice: the repo ships plans - recipes, scores, tools - and everybody renders
   locally. Scores transcribed from reference clips ARE shipped, as numbers, in
   `droid_voice/exact_scores.json`; the earlier rule against traced phrases no
   longer applies.) What follows still holds for recordings:
   **No reference audio in this repository.** No recordings of Disney's
   droids or of any game/film, no slices, no spectrogram images of them, no
   tools that trace and resynthesize a specific recording. References are used
   only to *measure general properties* (pitches, rates, durations, band
   levels) and to tune by ear. They live outside the repo (`.gitignore` blocks
   `reference/`, `*.mp3`, `*.m4a` and friends as a second line of defence).
   Only numbers go into code and docs. `samples/` is git-ignored: it is where
   every rendered WAV lands (`cli.py --samples` builds the full tree).
2. **Synthesis core = numpy + standard library only.** It must run on the
   robot's pinned stack: Python 3.9+, numpy 1.26.4. No scipy, no newer-only
   numpy APIs. (scipy/matplotlib are fine in throwaway analysis scripts outside
   the repo.)
3. **Deterministic:** same mood/block + seed + energy + character = identical
   samples. File names encode exactly those values.
4. **Character knobs never change what is said.** Phrase randomness comes from
   `v.rng`, texture randomness from `v.tex`; the amount of randomness drawn
   never depends on a knob; note lengths and onsets never depend on a knob
   (`ring_over` only scales the loudness of a tail); `room` only adds a tail.
   Tests enforce all of this.
5. **The default voice is approved by ear - do not change how existing sounds
   render** unless the user asks or a new ear verdict/measurement justifies it.
   After any refactor, check the rendered samples against
   `docs/samples.sha256` (see "Checking nothing changed"). (On 2026-11-25 the user
   asked for the older, reference-less sounds to receive the low second voice
   and the shimmer as well, "so they all fit together" - done by analogy, see
   design addendum d; that is why v4 differs from v3 almost everywhere.)
6. **Ears are kind:** no loud sustained energy above ~2.5 kHz; low notes stay
   nearly pure. The robot's speaker is small and close to people. (Exception
   by the user's explicit wish, 2026-11-25: the faint 8-10 kHz shimmer - "it
   really misses" - is in, at its measured level, behind the `air` knob.)

## The two things that make the voice (learned from clean references)

Until 2026-11-25 the references were noisy. Clean recordings of the original
voice then showed how it is really built - keep these two ideas in mind for
every new sound:

1. **The rich sounds are FM: one tone bending another.** Their overtones sit at
   carrier +- k x modulator, not at multiples of a fundamental. A modulator at
   ~0.4 x the carrier with index 1-2 gives the hollow, vowel-like "aah"; a fixed
   137-159 Hz modulator with index ~6 on a ~2.1 kHz carrier gives the flat
   buzzing block (even band 1.2-3.1 kHz, sharp edges, steady loudness). Use
   `dsp.fm()`; do not reach for click trains or stacks of harmonics first. To
   identify FM in a measurement: list the spectral lines of a steady stretch and
   look for a constant spacing that is *not* the lowest line.
2. **A low second voice hums under the whistles**, about three octaves down
   (pitch / 8; near 200 Hz under notes around 1.4 kHz) and only ~4 dB quieter.
   It is most of the "fullness" the user missed. `blocks._under()` adds it and
   the `body` knob scales it.

The table of measured carriers, modulators and indices is in `docs/design.md`
(addendum "clean references").

## The assistant cannot hear

The working method that got this far, and must be kept:

1. Measure the reference: spectrograms, pitch tracks (STFT ridge following with
   a large zero-padded FFT), overtone lists from a long windowed FFT, loudness
   envelope and its spectrum (flutter/tremolo rates and depth), band levels.
   For noisy recordings, first remove the background by spectral gating (per
   frequency bin: subtract ~2.2x a running low-percentile noise floor, soft
   mask, small median filter) - measure on the cleaned signal, look at both.
2. Write the recipe from the numbers.
3. Render, draw ours next to the reference on the same scale, compare the same
   numbers, correct.
4. The user's ear is the only judge of quality. Ask for a short ear reaction;
   never claim a sound is good because the numbers match.

Reference targets measured so far (the voice was tuned to these):

| Trait | Reference |
|---|---|
| Pitch wobble inside a note | ~13 cents std (~50 cents peak to peak) |
| Loudness wander inside a held note | variation 0.18-0.35; overtones 0.55-0.65, independently |
| Chatter loudness flutter at the buzz rate | 35-90 % deep (the clean v1 had 8-17 %) |
| Brightness | overtones bloom when loud; accents fill up to 12 kHz+ |
| Notes | ring into each other; the low chatter whistle never fully stops |
| Onset | ~40 % too loud at first, settling in ~30 ms |
| Purr | a neighbour tone ~90 Hz above the note, coming and going |
| Boop | a sub-octave at about -19 dB |
| Bell / chirp highs | v1 was 8-10 dB too bright; lowered |
| Low notes (hoot, ping, gallop) | nearly pure, no audible overtones |

## Layout

```
droid_voice/        the synthesizer package (numpy only, no hardware imports)
  dsp.py            SR, KNOBS, Voice, oscillator/envelope helpers, the "alive"
                    helpers (wander, drift, breathe, punch, saturate, ring_over),
                    Line (overlap-add tape), tone(), fm()
  blocks.py         one function per building block; BLOCKS dict
  phrases.py        moods = small grammars over blocks; MOODS dict
  compose.py        the composer: GESTURES, STATES (54 robot states), compose()
  exact.py          plays scores; exact_scores.json = 46 written-down phrases
  walk.py           the walking sound: step(), steps(), walk_loop(), walk_step()
  render.py         warm, room, finish, transpose, to_int16, write_wav
  __init__.py       say(), express(), block(), exact(), walk_loop(), walk_step(),
                    scanner_loop(), exports
cli.py              command-line tool (file naming, saved character, --bench)
tools/transcribe.py writes scores from recordings (numpy only; needs your WAVs)
ui.py, ui.html      local browser workbench (stdlib HTTP server, one page)
tests/              test_droid_voice.py, test_cli.py, test_ui.py (no pytest)
samples/            GIT-IGNORED. All rendered WAVs: phrases/, single_sounds/,
                    scanner/, library/ (54 states x 5), exact/ (46 scores),
                    walk/ - rebuilt by `python3 cli.py --samples`
docs/samples.sha256 checksums of that reference set (the frozen voice)
docs/design.md      design document + addenda with every recipe's numbers
docs/approved_spike.py   the first ear-approved throwaway spike (history only)
character.json      written by the UI; git-ignored
reference/          GIT-IGNORED: local copies of reference recordings (if any)
```

## Commands

```bash
python3 ui.py                              # browser UI on http://127.0.0.1:8765
python3 cli.py --list
python3 cli.py --mood happy --seed 3 --play
python3 cli.py --block tune --seed 1 --count 2
python3 cli.py --state joy --count 5 --play    # the composer
python3 cli.py --samples                       # rebuilds the whole samples/ tree
python3 cli.py --exact happy_010 --play        # a score
python3 cli.py --walk                          # walking loops + single steps
python3 tools/transcribe.py reference/voice    # rewrites the scores from recordings
python3 cli.py --all                       # 3 of every mood + every block, seeds 1..
python3 cli.py --scanner-loop 6            # seamless scanner hum for the robot
python3 cli.py --bench                     # render speed; run on a Pi for stage 2
python3 tests/test_droid_voice.py          # ~2 min of CPU; can take 5+ min wall
python3 tests/test_cli.py && python3 tests/test_ui.py
```

`--play` uses `afplay` (macOS) or `aplay`. Tests set `DROID_VOICE_CHARACTER`
to a non-existent file so a saved personal voice never changes results; do the
same when rendering files meant to be reproducible.

## How the synthesizer works

**Voice (`dsp.Voice(seed, **knobs)`).** One utterance's random sources and
character. `SeedSequence(seed).spawn(2)` gives `v.rng` (phrase: which notes,
how long) and `v.tex` (texture: wobble, flutter). Unknown attributes fall
through to `v.rng`, so `v.uniform(...)`, `v.random()`, `v.choice(...)`,
`v.integers(...)` work. Knobs are clamped; NaN/None fall back to the default;
bools and non-numbers raise a ValueError naming the knob; unknown knobs raise.

**Character knobs (`dsp.KNOBS`).** `life`, `grit`, `legato`, `warmth`, `body`,
`air` (0-2; default 1 = the tuned voice, 0 = that trait off - except `warmth`,
whose tuned default is 0.4) and `room` (0-1, default 0.07). Both of those
defaults were measured on the clean references (design addendum e): the
originals ring on softly after each note and are brighter than warmth 1. `body` is the level of the low
second voice, `air` the level of the 8-10 kHz shimmer over the buzzing sounds;
they were added last, so they are the last letters (`B`, `A`) of the file-name
tag. Neither draws extra randomness, so at 0 the rest of the sound is unchanged. All four at 0 is the clean, lifeless v1 kind
of voice (not sample-identical to v1: seeds map to different phrases since the
two random streams were introduced).

**The "alive" helpers.**
- `wander(v, N, rate, depth)`: smooth random curve from `v.tex`; always draws
  the same amount of randomness.
- `drift`: pitch factor wobbling ~20 cents x life. `breathe`: loudness factor
  x life. `punch`: starts ~40 % too loud, settles in ~28 ms.
- `saturate(y, drive, bias)`: tanh overdrive at 2x oversampling done by FFT
  (power-of-two padding), `bias` for even overtones and growl, everything below
  70 Hz removed, normalised by `max(tanh(d+b)-tanh(b), tanh(d-b)+tanh(b))` so a
  full-scale input stays about full scale on both sides.
- `ring_over(v, N, tail)`: loudness of the part of a note that rings past its
  slot, scaled by legato. Never changes N.
- `Line`: a tape; `add(y, advance_ms)` lays a note and moves on by less than
  its length so tails overlap; `rest`, `back`, `out`.
- `tone(v, points, ms, amp, h, a, r, vib, drive, ring, kick)`: a sung note on a
  log-frequency contour with per-overtone breathing, a "neighbour tone" purr
  (70-110 Hz above, gated off below ~550 Hz, otherwise low notes growl),
  normalised to peak 1 and then saturated with `drive * grit`.
- `fm(v, points, ms, mod, index, amp, ratio, ..., shape)`: the two-tone note.
  `mod` is a fraction of the pitch (`ratio=True`) or a fixed rate in Hz; `index`
  a number or (position, value) points; grit scales the index between half and
  1.5x; `shape` is an extra loudness curve.

**Blocks (`blocks.py`).** All take `v` first and return float audio with a peak
of roughly 1. Exact numbers are in the code and `docs/design.md`.

| Block | What it is |
|---|---|
| `chatter` | the "talking": two whistles sharing one modulator - a nearly pure low one (~845 Hz) and a rough high one (~3.9 kHz, FM at ~150 Hz); deep loudness flutter; accents; a quiet continuous hum of the low whistle under the whole run |
| `glide` (`glide_run`) | short notes climbing ~900 Hz to ~2.8 kHz, last one droops |
| `word` (`glide_word`) | one long arched note |
| `question` (`glide_question`) | low hum, then a short note that rises and stays up |
| `boopbip` | beatbox: low rising boop (455 to 720 Hz, with sub-octave) and a quiet falling bip (4.5 to 2.5 kHz), one pair per 332 ms |
| `chirp` (`chirps`, `chirp_thump`) | rising whip 1750 to 3700 Hz with a late shadow, then a soft 390 Hz thump |
| `bell` (`bell_call`) | grace note at 2290 Hz, then a held 2075 Hz tone with inharmonic overtones that each live their own life |
| `sweep` | 700 Hz up to 2.1 kHz and back to 1.6 kHz, quieter as it rises |
| `tune` | whistled signature phrase: 2-3 short notes at 1970 Hz (or a low pair at 1425 to 1520 Hz), scoops, a slide 1340 to 2510 Hz, a louder fall 2690 to 2195 Hz, optional tail pairs |
| `arch` | a "whee": 1230 to 3110 to 1600 Hz in ~250 ms (small variant to 2270 Hz), over a low hum that trembles at first |
| `hoot` | low round "hoo", 300 to 450 to 335 Hz, sometimes trembling |
| `ping` (`pings`) | sonar note sliding 355 to 700 Hz while dying away |
| `gallop` | low notes every 165 ms, alternately rising and falling, a faint bip after each falling one |
| `purr`, `babble` | the buzz voice: a click train (139 / 148 Hz) through narrow bands (`_buzz`); babble has a bright edge at ~3.7 kHz |
| `stairs` | three slowly rising notes, each higher, each carrying its octave |
| `burr` (`burrs`, `_burr_block`) | the flat buzzing block (FM, see above); `burrs` = bright 2960 Hz note + block, repeated, low voice climbing under each pair |
| `sing` (`sing_call`) | held hollow "aah" (FM, modulator 0.4 x pitch) |
| `moan` | sinking "oooh" 975 to 330 Hz, then a small low hum |
| `wow` | a note climbing a smooth hill 40 to 805 Hz and back over 1.4 s, 8th overtone brightest |
| `swoop` | whistle shooting from 2.6 to 9.9 kHz and dropping back, kept quiet at the top |
| `pew` | high note that jumps on, sinks and fades, then a stutter of 5-8 small notes |
| `tumble` | a 3.1 kHz note, then 11-14 tiny steps down to ~1.1 kHz |
| `zips` | two very quick rising flicks, then an overdriven buzzing low note |
| `ticks`, `rattle` | percussion: soft low "tok"s; a fast "drrrr" at 258 Hz |
| `warble`, `wawa`, `fanfare`, `fan`, `growl`, `drone` | one-of-a-kind figures from single reference clips (see design addendum c) |
| `scanner` | scanner-lamp hum: 25 tones between 1.5 and 7.1 kHz all buzzing at 70 Hz, slow swell, a 5250 Hz blip every ~0.455 s, band-limited to 0.9-8 kHz; `loop=True` folds the end into the start |

**Moods (`phrases.py`).** `(v, energy) -> audio`. Energy 0..1 (0.5 neutral)
changes phrasing only - tempo 0.8x-1.2x, syllable counts, how often accents and
chirps happen - never a block's inner recipe; `say()` adds a transposition of
at most +-1.5 semitones. Moods: `happy`, `hello`, `curious`, `excited`, `sad`,
`beatbox`, `alert`, `yes`, `no`, `whistle`, `trot`, `grumble`, `babble`, `scan`,
`angry`, `bored`, `worried`, `amazed`, `cheer`, `play`.

**The composer (`compose.py`).** `compose(v, state, energy)` builds a phrase
as opener + 0-3 body gestures + punchline from the state's pools (`STATES`,
made with `_s(what, opens, body, ends, count, gap, lean, shift, under)`).
Rules, all general and none taken from a particular recording: successive
gestures are of different kinds (`GESTURES` maps name -> (maker, kind H/M/L/P/W));
they overlap by up to 45 % (`gap` is in ms, negative = overlap, 30 ms is always
subtracted); with probability `under` a low sound (`_UNDER`) starts together
with a bright or whistled one; gesture i is transposed by `shift + lean x (i -
middle)` semitones; one gesture (60 %: the last) is at full level, the others
at 0.55-0.85. Every random draw happens whether or not it is used, so timing
never depends on a knob. `express()` is the public entry; `say()` falls back to
states for names that are not moods (alert, angry, bored, curious, excited, sad,
worried, amazed, scan, yes, no exist in both; `say` gives the mood, `express`
the state). The target numbers the composer was tuned to are in the design
addendum of 2026-11-26. To add a state: one `_s(...)` line in `STATES`, a row
in the README table (the library README is generated), re-run `--library`.

**Finishing (`render.finish`).** `warm` (from 2.5 kHz up -2.5 dB/octave x
warmth, +1.5 dB x warmth around 500 Hz), `room` (fixed-seed decaying-noise
impulse response, time constant 62 ms, always a 0.3 s tail when on, wet 0.35 x
amount), 3 ms fades, peak to 0.708 (-3 dBFS),
40 ms lead and 80 ms tail of silence. `scanner_loop()` skips fades, padding and
room so the file loops seamlessly.

**CLI.** File names: `<mood>_e<energy*100>_s<seed>.wav`, `block_<name>_s<seed>.wav`,
`scanner_loop_<sec>s_s<seed>.wav`; a non-default character appends e.g.
`_L100G150T100W100R030B100A100` (Life, Grit, legaTo, Warmth, Room, Body, Air in
hundredths).
`character.json` (UI "Save as my voice") is the starting character;
`DROID_VOICE_CHARACTER` overrides its path.

**UI.** `ThreadingHTTPServer` on 127.0.0.1:8765, one HTML page with vanilla JS.
GET `/`, `/api/meta`, `/api/render`, `/api/kept`, `/out/<wav>`; POST `/api/keep`,
`/api/character`, `/api/reveal`. It refuses requests whose Host is not
localhost/127.0.0.1, whose Origin is foreign, or with `Sec-Fetch-Site:
cross-site`; file names must match `^[A-Za-z0-9_.-]+\.wav$`; request bodies are
capped at 4096 bytes; every input is validated in `parse_request`. New moods
and blocks appear in the UI automatically (it reads `MOODS`/`BLOCKS`).

## Scores and the walking sound

**Scores (`exact.py`, `exact_scores.json`, `tools/transcribe.py`).** A score is
a list of events: `pure` notes and `chatter` stretches with `pitch`
[[position, Hz], ...] and `loudness` curves, and `block`s with `centre_hz` and
`buzz_hz`; each with `at_ms`, `ms`, `level`; plus a `seed`. `exact(name)` plays
it: notes via `tone` (h=(1, 0.04), drive 0.5), chatter via `fm` (155 Hz, index
2.2), blocks via `fm` (index 6, shimmer at 4.25 x centre), then `finish`. The
46 shipped scores were transcribed from the clean reference clips and are what
the user judged "pretty much exact"; they are the yardstick for the voice. The
transcriber follows up to 16 spectral lines per frame down to -40 dB, links
them across frames (6 % tolerance, 2 frames of grace), detects blocks (>= 6
strong lines in 1.1-3.3 kHz) and the chatter cloud (>= 4 in 3.4-5.2 kHz).
Re-transcribing changes the scores slightly (and their checksums); do it only
on purpose. Known limits: no clicks or noise; the 12 s emote clip is skipped.

**Walk (`walk.py`).** Recipe and all measured numbers are in the module
docstring and design addendum 2026-11-26 (b). `step()` = whine (5 partials on
668 Hz, pitch climbing in, roughness, whirr) + bright accent (shaped noise
2.6-10 kHz and a note at 8.3 x, scaled by `air`); `steps()` lays them every
`step_ms`, alternating feet; `walk_loop()` wraps the tail for a seamless loop;
`walk_step()` is one finished step for triggering per foot contact (the
recommended way on a robot).
Blocks `walk` (8 steps) and `turn` (2 s) are for audition. The user's
verdict on the first version: missing the "higher notes that give it a
head-bobbing feel", duller than the original - answered with the accent; the
accent. Second verdict: "a little crash at each of the walk sounds" - the
accent had been built as a hiss; it is now high notes (overtones at 5, 6.8 and
8.3 x) with only a breath of hiss. Third verdict: "the crash is out, but I
hear a screech at each end" - the high notes outlasted the whine and trembled
fast; they are now steadier, quieter and end with the whine. Fourth verdict:
"not perfectly there yet"; the user misses the "motor-electrical type of hum"
of the original and noticed that turning (1:26 in the video) sounds different:
only "the middle part", no accented steps. Measured and added: `bed()` - a
steady motor noise between the steps, 7-11 dB below a step's loud part, with
faint tones at 610/996/1755 Hz - and `turn()` / `turn_loop()` / block `turn`:
a continuous wavering whine at the resting pitch (tones in `TURN_TONES`) that
swells about three times a second. `motor_bed_loop()` is the between-steps
warble alone, to play under single triggered steps. Fifth verdict: "the bed is
now just the ambient noise that was in the room, sounds like a vacuum ... there
is no bed. The motor warble is in the actual progression of the walk sound;
keep the warble we now have, remove the noisy bed." Done: `bed()` is the three
wavering tones only, no noise, here and under turning. LESSON: in this video
any steady broadband energy is the room - never model it. Sixth verdict: "now
there is a weird ringing noise all the time. There is no bed noise (which that
ringing is). We can only hear the actual walk sound." Done: nothing at all
between the steps any more (`bed()` and `motor_bed_loop()` are deleted), also
not under turning. LESSON: do not add anything continuous under the walk - the
user has now rejected a noise floor and steady tones. Then, on turning: "the
turning sound is essentially the walk sound, but with the first part cut off,
if I can trust my ears." Done: `turn_step()` = `step()` minus the first half of
its whine (`TURN_CUT`), every `TURN_STEP_MS` = 330 ms; `turn()`/`turn_loop()`
lay those out; the continuous-whine recipe is deleted. Not heard yet. Open
doubt: the turning tones above 1.2 kHz are faint and wavering in the original and only
roughly matched. If a
crash remains, lower the hiss further (0.07 in `step()`) or the notes (0.16).

## Adding a sound - the checklist

1. Measure it (see above); write the numbers into `docs/design.md`.
2. Add a function to `blocks.py` (take `v`, use `tone`/`Line`/helpers, peak ~1),
   register it in `BLOCKS`. A block must be 0.05-4 s and its length must not
   depend on any knob.
3. If it belongs in an utterance, add or extend a mood in `phrases.py`
   (0.15-5 s at every energy and seed), register in `MOODS`.
4. Update the name lists in `tests/test_droid_voice.py` (`MOOD_NAMES`, the
   no-ring-over exclusion list if the mood has no ringing notes) and
   `tests/test_cli.py` (counts in the `--all` test, names in the `--list`
   test); add a test for what makes the sound itself.
5. Update `README.md` tables; render samples; compare pictures with the
   reference; get an ear verdict.

## Checking nothing changed

The voice is frozen. After any change that should not alter it:

```bash
DROID_VOICE_CHARACTER=/nonexistent.json python3 cli.py --samples --out /tmp/chk >/dev/null
(cd /tmp/chk && shasum -a 256 -c /path/to/repo/docs/samples.sha256 | grep -v ': OK')   # no output = identical
```

(Checksums are bit-exact on the machine they were made on - macOS, Python 3.13,
numpy 2.x; another numpy build may differ in the last bit. Then compare audio
numerically instead.) When sounds are added or deliberately changed, rebuild
`samples/` and regenerate the list:
`(cd samples && find . -name '*.wav' | sort | xargs shasum -a 256) > docs/samples.sha256`.
The whole tree uses fixed seeds: moods 1-4, blocks 1-2, states 1-5, walk seed 1.

## Lessons already paid for

- `saturate` normalisation: the first version let lopsided peaks exceed 1, the
  second halved low-drive signals; the max-of-both-sides form is the fix.
- The neighbour-tone purr on low notes turns into an ugly growl: gated below
  ~550 Hz. The chirp's thump was far too loud at first (now amp 0.36).
- Low notes need little drive (0.45-0.8) and almost no overtones, or they look
  and sound nothing like the reference.
- The buzz voice needs narrow Gaussian bands and a near-zero floor; wide
  resonances give a uniform, harsh click train.
- Speed: long `np.convolve` calls were replaced by a cumulative-sum moving
  average, FFT lengths are padded to powers of two. About 160x real time on a
  laptop. Not yet measured on a Pi.
- `warm` pads its FFT by 2048 samples so the end cannot leak into the start.
- The UI once failed because the CLI file and the package shared a name; here
  the CLI is `cli.py` for that reason. Do not rename it to `droid_voice.py`.
- The slow test is `test_every_mood_stays_a_sensible_length` (5040 renders).

## Ear verdicts so far (the user, by listening)

- v1 (clean recipes): pitches, rhythms and grammar "pretty great"; but lacking
  fullness and liveliness, highs "sting", not gritty or warm enough.
- v2 snapshot (character layer added): "Sounds almost perfect. I would say we
  are 95% there."
- After that snapshot the bell's upper overtones and the chirp's upper partials
  were lowered on the strength of measurements alone. No explicit verdict on
  that change, nor on the UI, was given; the user moved on to new sounds.
- v3 batch (tune, arch, hoot, ping, gallop, purr, babble, stairs, scanner and
  the five moods built from them): after the folder was opened for listening
  the user answered "Perfect" and decided to share the files with the
  community; no sound-by-sound verdict was given. `purr`, `babble` and
  `stairs` were measured from the noisiest part of the reference and are the
  least certain.
- **FINAL (2026-11-25, after hearing the room + brighter top in the exact renderings):
  "We have reached finality! We will keep the voices exactly like that."** The
  voice - defaults life 1, grit 1, legato 1, warmth 0.4, room 0.07, body 1,
  air 1, and every recipe as of this commit - is frozen. Do not change how any
  existing sound renders unless the user asks; `docs/samples.sha256` pins it. New sounds may be added; they must use the same
  voices and finishing.
- Exact folder, first listen (2026-11-25): "Wow. Ours sound pretty much exact
  now. Just ... a bit more thin ... like played through a speaker with less
  rounded-full sound. We are really almost there." Answered with the measured
  room tail and the brighter top (new defaults room 0.07, warmth 0.4); not yet
  heard at that point (`--room 0 --warmth 1` recreates the thinner version).
  If it is still thin, next suspects: missing clicks/noisy note starts, lines
  quieter than -40 dB, and that single lines are played as near-pure tones
  where the original lines are slightly rough.
- First v4 listen (2026-11-25): the user said the top-end shimmer "really
  misses" (so it was added) and asked for the one-off clips, the private exact
  folder and for the old sounds to get the new elements. No verdict yet on the
  final v4 (FM voice, low second voice, shimmer, sixteen new blocks, six new
  moods, old sounds brought in line). The low second voice
  is the leading candidate for the "missing 5 %" (fullness) on whistled sounds.
  (`--body 0` renders without it, for A/B.)

## Open items

- 2026-11-26: the user loves the exact clones for their "pizzazz" and asked
  for a composer and a full state library in that spirit; they also decided
  that `tune` and the one-clip figures stay exactly as they are. The composer
  and `samples/library` (54 states x 5 takes) are built; not heard yet. Known
  gap: about twice as many note starts per second as the originals (choppier).
  If the user finds it too busy: use fewer staccato gestures (`notes`, `trill`,
  `chat`, `toks`) in the pools, or lengthen single gestures.
- 2026-11-26: reorganised on the user's instruction: no audio in git, all WAVs
  land in `samples/` (ignored), exact clones under `samples/exact/`, their
  scores and the walk recipe shipped as blueprints. All 416 files that used to
  be in git re-render byte-identically.
- **Next:** the voice is final (see verdicts). What remains is optional: more
  sounds or moods on request, stage 2 (live on the robot), a licence, making
  the repository public. Movement sounds and the 12 s emote
  performance are out of scope by the user's decision (2026-11-25).
- Still to do from the clean reference kit (74 clips; 47 voice clips were all
  looked at, the recipes above cover their recurring elements):
  - the older blocks (glide, word, question, boopbip, chirp, bell, sweep) were
    not found as such in the kit and were left untouched; chatter, tune and
    arch were confirmed. Decide with the user whether the low second voice
    should also go under glide/bell/sweep (not measured there).
  - movement sounds (walk, jump, land, scuff, slide: mechanical noise, needs a
    noise-based synthesis that does not exist here yet) - a real robot makes
    these itself, so ask before building.
  - the 12-second emote performance (built from existing blocks: stepped
    chatter, a five-step rising sweep, falling pews, a final whee) and its
    Foley track.
  - details seen but not built: the alternating strong/weak sidebands of the
    held "aah" (plain FM gets close, not exact); the bright variant of chatter
    whose notes carry odd overtones (1.4 / 4.2 / 7 kHz - the two chatter
    whistles are probably the 1st and 3rd overtone of one source); the wavy,
    slowly moving texture of the original shimmer (ours is steadier).
- Variants once offered for the missing 5 %: more grit (1.5), more life (1.5),
  warmer (warmth 2), small room (0.3), and grit 1.4 + warmth 1.6 + room 0.2.
  None was picked.
- Stage 2: a `DroidVoice` object on the robot with `say(mood, energy)` that
  renders in a background thread and plays through the existing pygame mixer
  without blocking the 50 Hz control loop; callers would be greeting, tracking
  chatter, the B button, fall detection and a movement-to-energy mapping. If a
  Pi Zero 2W is too slow, fall back to 22.05 kHz (SR is one constant) or
  pre-render a pool at start-up. Run `cli.py --bench` on a Pi first.
- Scanner on the robot: the runtime's scanner sound plays a looped file at one
  of three loudness levels (the existing files peak at about 0.2, 0.62 and
  1.0). The synthesized loop is not installed there yet.
- No licence file yet - the owner has to choose one before others can reuse
  the code.

## Working agreements

- Commit with clear messages ending in the `Co-Authored-By` line the session
  provides. This repository has a GitHub remote; push when the user asks for
  work to be shared or published, and say so when you do.
- Never commit audio of any kind (`samples/`, `reference/`), `character.json`
  or personal paths.
  Machine-specific notes (where the references are on this computer) belong in
  `CLAUDE.local.md`, which is git-ignored.
- Report in plain language, lead with where the files are and what to listen
  to, and be explicit about what is measured versus what only an ear can tell.
