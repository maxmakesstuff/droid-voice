# Droid Voice - design

Date: 2026-11-23, with addenda. Status: built.

> This document was written while the synthesizer still lived inside the Open
> Duck Mini runtime repository. Paths such as `mini_bdx_runtime/...` and
> `tools/droid_voice/...` refer to that layout; in this repository the package
> is `droid_voice/`, the command-line tool is `cli.py` and the tests are in
> `tests/`. The recipes and measured numbers are unchanged.

## Intent

Give the Open Duck Mini its own voice: a synthesizer that speaks the BDX-droid
"language" (chirps, whistles, warbles, beatbox-style rhythm) instead of replaying
the same six WAV files. Every utterance should be new but recognisably the same
creature.

Two stages. This document covers stage 1 in full and fixes the constraints that
keep stage 2 possible.

1. **Stage 1 (this project):** a tool on the Mac that generates new sounds as WAV
   files, to be copied into `mini_bdx_runtime/assets/` and played by the existing
   `Sounds` class.
2. **Stage 2 (later, separate design):** the same synthesis code runs on the duck
   and speaks in reaction to movement and emotes.

## Goals

- Six approved sound "building blocks" (below), each a small synthesis recipe.
- A phrase generator that combines blocks into whole utterances from a mood name
  and a seed. Same mood + same seed = identical audio. Different seed = a new
  utterance in the same mood.
- A command-line tool: generate N utterances for a mood, write WAVs, optionally
  play them on the Mac.
- The synthesis core is one importable module set with no hardware imports, so
  stage 2 can call it on the Pi unchanged.

## Non-goals (stage 1)

- No hooks into the walk loop, head puppet, web UI or `TrackingChatter`.
- No mapping from IMU / movement to sound.
- No BD-1 voice (the full harmonic warbling one). Possible second voice later.
- No machine learning, no voice conversion.

## Anti-goals

- **No Disney audio in the repo or in the output.** No samples, no slices, no
  traced copies of specific phrases. The reference recordings were used only to
  measure general properties (bands, rates, durations) and to tune by ear. Do not
  commit the reference recordings, their spectrograms, or tools that resynthesize
  them.
- Sounding like a computer: hard steps, exact repetition, buzzy pulse trains.
- Hurting ears: loud sustained energy above about 2.5 kHz. The duck's speaker is
  small and close to people at a tradeshow.

## Constraints

- **Dependencies: numpy and the standard library only** for the synthesis core.
  (numpy 1.26.4 is pinned on the robot; do not use newer-only APIs.)
- **Must be importable without the `mini_bdx_runtime` package `__init__`**, which
  imports onnxruntime. The existing off-robot tests in this repo are run flat
  from their own directory (`python3 test_x.py`, no pytest); follow that pattern.
- **Output format:** mono, 16-bit PCM, 44100 Hz, to match the existing assets.
- **Stage-2 speed budget:** rendering must be fast enough for a Pi Zero 2W to
  produce an utterance before it is needed. Target on the Mac: at least 50x
  faster than real time (a 2 s utterance in under 40 ms). All synthesis is
  vectorised numpy over whole events; no per-sample Python loops.
- **Phrase-at-a-time rendering:** the unit of work is one utterance rendered to
  one array. This is what stage 2 will do in a background thread and hand to
  `pygame.mixer.Sound`.
- Repo rules: commit locally only, never push without being asked.

## The approved sound

A throwaway spike was tuned by ear over two rounds and approved ("these sound
honestly pretty great"). Its code is kept as the reference for the recipes and
starting parameter values:
`docs/approved_spike.py`.
It is a reference, not code to import. The real implementation must reproduce
its sound; rewrite it cleanly.

| Block | Recipe (as approved) |
|---|---|
| **Chatter** (the "talking") | Two whistles sharing one modulator, like a songbird. Low: a nearly pure sine near 845 Hz (sometimes 1000 Hz, or starting at 1200 Hz and falling to about 950 Hz on accents), lightly modulated. High: a sine near 3.9 kHz, frequency-modulated at about 150 Hz (index about 2.2), giving a rough flutter. Syllables 45-180 ms, gaps 15-85 ms, about 7 per second. Accents open with 40 ms of faster, deeper modulation (270 Hz). Occasional "growly" syllable: 75 Hz modulation, index 5, high voice falling 4050 to 3200 Hz. |
| **Glide** | Near-sine with faint 2nd and 3rd overtones. Runs of 25-115 ms syllables climbing 900 Hz to 2.8 kHz and drooping at the end; arched "words" of 350-680 ms (e.g. 600, 1500, 700 Hz); a low-then-rising question shape. |
| **Boop-bip** (beatbox) | Low "boop": sine rising 455 to 720 Hz in 88 ms. Answer "bip": 85 ms smooth fall 4500 to 2550 Hz with two quieter parallel partials (x0.79, x0.61) and a faint step ripple. One pair every 332 ms, bip on the off-beat. |
| **Chirp** | Rising "whip" 1750 to 3700 Hz in about 115 ms, 65 % smooth glide blended with 35 % stepped pitch, soft swell, then a 390 Hz thump. Each repeat varies a few percent in pitch and timing. |
| **Bell** | Held 2075 Hz tone, 350 ms, with inharmonic partials at x1.41, x2.26, x2.62, x3.03 that each wobble slowly at their own rate; led in by a 65 ms grace note at 2290 Hz. |
| **Sweep** | Sine sliding 700 Hz up to 2100 Hz and settling back to 1600 Hz over 400 ms, getting quieter as it rises, almost no overtones. |

What made it creature-like rather than machine-like, and must be preserved:
small random variation of pitch and timing on every event, swelling (not flat)
loudness within a syllable, soft attacks, and no exact repeats.

## Approaches considered

1. **Voice kit plus phrase grammar (chosen).** Each block is a synthesis recipe;
   a grammar strings blocks into utterances from mood controls. Fully generated,
   numpy only, renders an utterance at a time, so it carries over to the duck.
2. **Trace and resynthesize the references.** Closest fastest, but the output
   would be copies of Disney's phrases and it cannot invent new ones. Rejected;
   conflicts with the release anti-goal.
3. **Continuous live synth modulated sample-by-sample by the IMU.** Most
   reactive, but risky in Python on a Pi Zero 2W, and real droids speak in
   discrete utterances. Rejected for now; approach 1 does not close it off.

The author picked approach 1.

## Design

Three layers, each usable without the one above.

**1. Blocks.** One function per building block. Input: parameters (durations,
pitches, a random generator). Output: a float numpy array at 44.1 kHz. Shared
helpers for oscillator phase, envelopes and log-frequency contours.

**2. Phrases.** A phrase is a list of events (block, parameters, gap) produced by
a mood's grammar from a seeded random generator. Moods are data plus small rule
functions, not hand-written fixed sequences, so each seed gives a new utterance.
Starting moods (my proposal, taken from the spike phrases plus what the duck's
existing behaviours need):

| Mood | Character | Used for (stage 2) |
|---|---|---|
| `happy` | chatter with bright accents, a chirp or two | default chatter while tracking a face |
| `hello` | bell call, then short chatter | greeting a new face |
| `curious` | short chatter ending in a rising question glide | head tilt, something new |
| `excited` | sweep, fast chatter, chirps, rising glide run | sprint, being played with |
| `sad` | slow falling glides with slight vibrato | being ignored, low battery |
| `beatbox` | boop-bip pattern with chirps on top | walking rhythm, showing off |
| `alert` | one sharp chirp or short rising glide | startled, fall detected |
| `yes` / `no` | two quick rising notes / two falling notes | acknowledging a button |

Each mood also accepts `energy` (0-1); 0.5 is the approved sound. Energy steers
the grammar, not the recipes (my call): tempo and gap length, number of
syllables, how often accents and chirps occur, which blocks are chosen, and the
contour targets of glides. It may also transpose a whole utterance by at most
plus or minus 1.5 semitones. It never changes the internal ratios of a block
(modulation rates, partial ratios, the chatter's two-voice spacing). This is the
handle stage 2 will drive from movement.

**3. Rendering and output.** Render a phrase to one array, peak normalise to
about -3 dBFS, short fades at both ends, write WAV with the standard library.
There is **no global high-frequency filter** (my call): the approved blocks
already contain their own loudness choices (the sweep fades as it rises, the bip
is quieter than the boop) and a filter would change what was approved by ear.
The ear-safety rule is applied where material is created instead: any *new*
sustained tone (longer than about 150 ms) above 2.5 kHz that a grammar
introduces gets a per-event gain of at most 0.6. With `energy` at 0.5 and no
transposition, the six blocks must match the approved spike.

**Command-line tool.** In `tools/droid_voice/`. Roughly:

    python3 tools/droid_voice/droid_voice.py --mood happy --count 5 --seed 1 --out out/
    python3 tools/droid_voice/droid_voice.py --mood curious --energy 0.8 --play
    python3 tools/droid_voice/droid_voice.py --block chatter --play      # audition one block
    python3 tools/droid_voice/droid_voice.py --all --out out/            # a starter set of every mood

`--play` uses `afplay` on macOS. File names carry mood and seed so any sound can
be regenerated exactly.

**Where the code lives.** Synthesis core in
`mini_bdx_runtime/mini_bdx_runtime/droid_voice/` (so it ships to the robot with
everything else and stage 2 can import it); the CLI in `tools/droid_voice/` as a
thin wrapper. The old `tools/duck_voice/` is deleted completely, including its
voice-conversion mode and its `out/` WAVs, with no replacement (the author:
"fully discarded").

**No change to what the robot plays.** Stage 1 adds no files to
`mini_bdx_runtime/assets/` (the B button picks randomly from every WAV there and
`animation_player.py` names the current six). The tool writes to an output
folder that is git-ignored; the author picks by ear what to copy to a duck.

**Pi speed is not proven in stage 1** (my call). The tool gets a `--bench` flag
that prints render time versus audio length per mood, so the same command can be
run on a Pi later. The sample rate is one constant in one place so a 22.05 kHz
fallback stays cheap.

**Tests** (flat, no pytest, like the neighbouring `test_*.py`):
same seed gives identical samples; different seeds differ; every mood and block
renders without NaN or clipping; durations fall in sane bounds (0.15-5 s; a slow `beatbox` runs about 4.5 s); each
block has its energy where the recipe says (e.g. chatter: a peak near 845 Hz and
a band at 3.4-4.4 kHz, near silence between 1.6 and 3 kHz); render speed meets
the 50x budget; WAV header is mono/16-bit/44100.

## Stage 2 outline (not built now, shapes the above)

A `DroidVoice` object on the robot with `say(mood, energy)`: renders in a
background thread, plays through the existing pygame mixer, never blocks the
50 Hz control loop. Callers would be `TrackingChatter`, the B button, greeting,
fall detection, and a movement-to-energy mapping. Gated by the existing
`speaker` feature flag. If Pi Zero 2W rendering is too slow, fall back to
22.05 kHz or pre-render a pool at start-up.

## Left to the builder

- Internal module split, function names, parameter data structures.
- Exact grammar rules per mood, as long as each matches its character above and
  uses the approved block recipes.
- Exact shape of the high-frequency loudness reduction.
- Exact CLI flag names.

## Acceptance

The author listens. The blocks must sound like the approved spike files, and the
moods must be told apart by ear. Automated tests cover everything except taste.

## Addendum 2026-11-24: the voice comes alive (character), and a UI

**Feedback after the first full listen:** close to the originals, but lacking
"fullness" and "liveliness"; highs sting and feel less rounded; the originals are
gritty, imperfect, vary in loudness while they play, and feel warmer.

**What measuring the reference recordings showed** (ours before -> reference):

| Trait | Ours (v1) | Reference |
|---|---|---|
| Pitch of a held note | perfectly steady (0 cents) | wanders ~13 cents (about 50 peak to peak) |
| Loudness inside a held note | flat | wanders 20-35 %, overtones 55-65 % each on their own |
| Loudness flutter in chatter (at the buzz rate) | 8-17 % | 35-90 % |
| Overtones | fixed, only two narrow bands | bloom when loud: accents fill the spectrum to 12 kHz+, quiet parts stay pure |
| Between notes | silence | notes ring into each other; the low chatter whistle never stops |
| Note start | smooth fade-in | starts ~40 % too loud, settles in ~30 ms |
| Tones | single sine | now and then a neighbour ~90 Hz away joins (a purr) |
| Bell / chirp highs | 8-10 dB louder than the reference | - |

**What changed in the synthesizer** (pitches, rhythms and the grammar are the
ear-approved ones and did not change):

- `dsp.Voice` carries one utterance's random sources and five *character knobs*:
  `life` (pitch wobble, loudness wander), `grit` (loudness flutter, overdrive that
  grows overtones with loudness), `legato` (ring-over, the chatter hum),
  `warmth` (highs fall 2.5 dB/octave above 2.5 kHz, +1.5 dB around 500 Hz) and
  `room` (a short wash of reflections; default 0 because the reference is dry).
  1.0 is the tuned voice; all at 0 is a clean, steady voice like the first version
  (not sample-identical to it: seeds map to different phrases now).
- Phrase and texture use separate random streams and every note keeps its length
  whatever the knobs say, so a knob never changes what is said or when - only how
  it sounds (`room` adds a tail at the end). The UI depends on this.
- The overdrive runs at double sample rate so new overtones do not fold back.
- This supersedes the earlier call "no global tone shaping": `warmth` and `room`
  are a final stage in `render.finish`.

**My calls** (not heard by me - set from measurements, to be confirmed by ear):
knob defaults; bell upper overtones roughly halved and the chirp's upper partials
reduced, both to the reference level; the chirp snaps on and fades instead of
swelling; the thump under a chirp is quieter and overlaps it.

**Cost:** rendering dropped from ~1000x to ~160x real time on the Mac. Still
unmeasured on a Pi.

**UI:** `tools/droid_voice/ui.py` (standard library + numpy, listens on
127.0.0.1 only) serves one page: mood and block buttons, energy, sound number,
the five knobs, play / new sound / keep, a comparison against the old clean
voice, and a picture of the sound. "Save as my voice" writes
`tools/droid_voice/character.json`, which the command-line tool then starts from.
File names carry a character tag when it differs from the built-in voice.


## Addendum 2026-11-25: second batch of sounds, and the scanner hum

Measured on a second, noisier reference recording (background noise removed by
spectral gating before measuring) and on the robot's existing scanner-lamp
sound. As before: only numbers were taken, no audio.

| Block | Recipe |
|---|---|
| `tune` | 2-3 notes of ~40 ms at 1970 Hz (or two at 1425 to 1520 Hz), 1-2 scoops 1800 to 2115 Hz, a slide 1340 to 2510 Hz in ~130 ms, then the loudest note falling 2690 to 2195 Hz in ~95 ms; optional tail of small note pairs around 1.45 and 2.1 kHz. Occurs six times in the reference - a signature. |
| `arch` | 1230 to 3110 to 1600 Hz in ~250 ms (small: 1330 to 2270, lingering, to 1550 Hz); underneath a hum rising 350 to 480 Hz that trembles at 70-90 Hz for its first ~100 ms. |
| `hoot` | nearly pure, 300 to 450 to 335 Hz in ~175 ms; sometimes a 34-66 Hz tremble. |
| `ping` | nearly pure, 355 to 700 Hz in ~275 ms, loudest right after the start and dying away; sometimes an 18-47 Hz tremble. One every ~0.9 s in the reference. |
| `gallop` | low notes every 165 ms, alternately 425 to 615 Hz and 520 to 335 Hz, a faint falling whip (the `bip`) after each falling one. |
| `purr`, `babble` | a click train (139 / 148 Hz) through two or three narrow bands: purr 833 + 1460 Hz; babble ~850 + ~1320 Hz and a bright edge at 3.45-3.9 kHz, nearly nothing between 2 and 2.8 kHz. Babble syllables: 35-80 ms, some 130-200 ms, 35-70 ms apart. |
| `stairs` | three rising notes of ~255 ms: 930 to 1060 Hz (octave louder than the note), 1280 to 1480 Hz, 1615 to 1760 Hz. |
| `scanner` | 25 tones between 1.5 and 7.1 kHz (strongest: 3773 and 4414 Hz), each frequency-smeared by a common 70 Hz buzz that also pulses the loudness (overall loudness variation 0.6, as measured); a faint hiss; slow swell; a ~95 ms blip at 5250 Hz every ~0.455 s; nothing below 0.9 or above 8 kHz. `droid_voice.scanner_loop()` returns it as a seamless loop. |

New moods: `whistle`, `trot`, `grumble`, `babble`, `scan` (see the README).
The low notes are kept nearly pure (little overdrive): in the reference they
have no audible overtones.


## Addendum 2026-11-25 (b): clean references - how the voice is really made

Clean recordings of the original voice became available (kept outside the
repository; only numbers were taken). They settle what the noisy references
could not show.

**1. The rich sounds are FM: one tone bending another.** Their overtones are
not a harmonic series but carrier plus/minus multiples of a modulator:

| Sound | Carrier | Modulator | Index (about) |
|---|---|---|---|
| held "aah" | 1031 Hz | 414 Hz (0.4 x carrier) | 1.5-2 |
| sinking "oooh" | 975 to 330 Hz | 0.42 x carrier | 1.0 falling to 0.15 |
| buzzing block | ~2140 Hz | 137-159 Hz, fixed | ~6 (an even band 1.2-3.1 kHz, sharp edges, nearly constant loudness - not a click train) |
| tumbling note | 3110 Hz, then steps | 0.105 x carrier | ~1 |
| bored "peeew" | 2495 sinking to 2050 Hz | 143 Hz, fixed | ~0.12 |
| angry low buzz | 440 to 600 Hz | 50 Hz, fixed | ~0.9, heavily overdriven |
| chatter (unchanged) | 1.1-1.4 kHz and 3.8-4.7 kHz | ~158 Hz | as before |

`dsp.fm()` is the primitive for all of them.

**2. A low second voice hums under the whistles.** Under a 1967 Hz note sits a
248 Hz tone only about 4 dB quieter (ratio about 8); under notes around 1.4 kHz
it sits near 205 Hz (ratio about 6.8); under the stutter of the "peeew" at
158 Hz. It follows the whistle's contour. `blocks._under()` adds it; the new
`body` knob sets its level (0 = the thinner voice of v3).

**3. The whistled phrase, the chatter and the "whee" were confirmed** to within
a few Hz of what the noisy reference had given (e.g. notes at 1975 Hz, the slide
1359 to 2496 Hz, the fall 2689 to 2191 Hz). The low hum under the "whee" was
corrected to the clean measurement (205 rising to ~370, dipping, then to ~495 Hz)
and a buzzing block may now join its descent, as in the reference.

**New blocks** (numbers are in `blocks.py`): `burr`/`burrs` (bright 2960 Hz
note, then a block, low voice 330 to 450 Hz under each pair, one pair per
200 ms), `sing`, `moan`, `wow` (a note climbing along a smooth hill from 40 to
805 Hz and back over 1.4 s, its 8th overtone the brightest line), `swoop`
(2.6 to 9.9 kHz in 95 ms and back down from 6.7 to 2.4 kHz, low voice 445 to
660 Hz and 600 to 215 Hz), `pew` (with 5-8 stutter notes at 1470 to 1385 Hz,
each ~45 ms, ~78 ms apart), `tumble` (11-14 steps of ~28 ms from 2880 down to
1075 Hz), `zips` (1390 to 1660 Hz and 586 to 855 Hz in ~32 ms each, then the
buzzing low note), `ticks` (soft low "tok"s, one per ~190 ms), `rattle` (258 Hz
pulses every 62 ms). **New moods:** `angry`, `bored`, `worried`, `amazed`,
`cheer`, `play`.

**Deliberately left out, for the ears:** the originals carry a faint shimmer at
8-10 kHz over many sounds and bright accents up to 10 kHz. The synthesizer keeps
the top quiet (the `swoop` fades as it rises).

**Not built yet:** the movement sounds (footsteps, jump, land, scuff, slide -
mechanical noise, a different kind of synthesis; a real robot makes its own),
and the twelve-second emote performance (it is made of the blocks above:
stepped chatter, a five-step rising sweep, falling "pew"s, a final "whee").


## Addendum 2026-11-25 (c): the shimmer, and six one-of-a-kind figures

**Shimmer (`air` knob).** The earlier decision to leave the 8-10 kHz shimmer out
was reversed after listening: without it the buzzing sounds lack sparkle.
Measured against everything below 5.5 kHz: over the buzzing block -18 dB at
7-8.5 kHz, -12 dB at 8.5-10 kHz, -22 dB at 10-12 kHz; over the bright note before
it -11 dB at 8.5-10 kHz; over the rising "whee" about -22 dB. Plain whistled
notes, the "peeew" and ordinary chatter have none. It is built as a faint copy
of the note far up (block: 4.25 x its centre, index 6) shaken by the same second
tone; `fm(..., air=(Hz, index, level))`. Levels are set so that the finished
sound (after the warmth filter) matches the measurement.

**One-of-a-kind figures** (each seen once or a few times): `warble` (a low
"dup", then 7-9 random hops of ~14 ms drifting from 2.45 to 3.65 kHz over the
low voice rising 363 to 700 Hz, shivering at ~29 Hz), `wawa` (low voice 300 to
686 to 215 Hz as FM with ratio 1.37, a second note flipping between about 2.1
and 1.5 kHz, a 156 Hz hum), `fanfare` (rich swell 234 to 873 to 305 Hz, then
buzzing held notes at ~2.0 kHz with a 105 Hz modulator and at 2.64 kHz), `fan`
(five taps at 650 Hz every 62 ms, two rich rising notes whose second overtone
is the loudest), `growl` (600 to 1040 Hz with a 63 Hz modulator, overdriven,
snapping up to 3.15 kHz, then flat notes at 700 and 1930 Hz), `drone` (414 to
535 Hz, FM ratio 1, high index). They appear as options inside the moods
`angry`, `bored`, `cheer` and `play`.


## Addendum 2026-11-25 (d): the older sounds brought in line

So that the whole voice hangs together, the sounds that have no clean
reference of their own received the two elements found in the clean ones. This
is by analogy, not by measurement, and was done at the owner's request.

- **Low second voice** (`_under`, never below 150 Hz, level 0.4-0.5 of the note):
  under every note of `glide`, under `word`, the asking note of `question`,
  `sweep`, `bell` (259 Hz under the 2075 Hz tone), `chirp`, the three `stairs`
  notes, and under the whistled notes (above 1 kHz) of the moods `yes`, `no`,
  `alert` and `sad`. Sounds that are themselves low (boop, hoot, ping, gallop,
  thump) are the low voice already and were left alone.
- **Shimmer** (`air`): on chatter *accents* (a rough copy of the low whistle at
  its fifth overtone, about 5-6 kHz - the clean reference shows accents with
  odd overtones), on `chirp` (as on the "whee") and faintly on the buzz voice
  (`purr`, `babble`: overtones of the click train at 8.5-9.7 kHz). Ordinary
  chatter syllables and plain whistled notes carry none, as measured.

With `body` 0 and `air` 0 the notes themselves are as before (the random
streams moved, so files are not sample-identical to v3).


## Addendum 2026-11-25 (e): why the voice sounded thin - room and top end

Playing the reference phrases through the synthesizer (a private listening
test) the owner found the result "pretty much exact", only thinner, "like a
speaker with less rounded, full sound". Two measurable causes:

- **The originals are not dry.** After a note stops, the level falls by about
  28 dB at once and then decays evenly in all bands by ~14 dB per 100 ms (a
  reverberation time of roughly 0.4 s). `render.room` now decays at that rate
  (time constant 62 ms, fixed 0.3 s tail) and the `room` knob defaults to 0.07,
  which gives that level.
- **The top end was filtered more than theirs.** Band by band (46 clips,
  energy-weighted) our renderings were level with the originals up to 1.4 kHz
  and then fell away: -1 dB at 1.4-4 kHz, -2.7 dB at 4-5.6 kHz, -3.6 dB at
  5.6-8 kHz, -6 dB at 8-11 kHz - the shape of the warmth filter. The `warmth`
  knob now defaults to 0.4 (1 dB per octave above 2.5 kHz instead of 2.5), which
  leaves about -2 to -3 dB above 4 kHz, part of which is detail the listening
  test does not follow. Warmth 1 is the earlier, darker voice.


## Addendum 2026-11-26: the composer and the state library

With the voice final, what the owner still missed was the "pizzazz" of the
original phrases. Measured on 46 reference clips against our mood phrases (same
analysis for both; general statistics only, no sequences were taken):

| | originals | our moods | composer |
|---|---|---|---|
| length | 0.86 s | 1.32 s | 0.89 s |
| silent inside the phrase | 10 % | 19 % | 10 % |
| sounds layered at once (of 5 bands) | 1.7 | 1.9 | 1.8 |
| different textures per second | 11.0 | 9.1 | 10.7 |
| note starts per second | 5.6 | 9.8 | 9.9 |

So liveliness is not "more notes": the originals are short, hardly ever
silent, and change texture constantly. `compose.py` builds phrases to those
rules: opener, zero to three body gestures, punchline; each gesture of a
different kind than the one before (bright, whistled, low, percussive, wide);
gestures overlap by up to 45 %; a low sound often slips in under a bright one;
the phrase leans up or down by a set number of semitones per gesture; one
gesture (usually the last) is the loud one. Still open: our phrases start about
twice as many notes per second as the originals - they are choppier.

`STATES` holds 54 states (meaning, three gesture pools, count, spacing, lean,
overall pitch shift, how often a low sound joins). `droid_voice.express(state,
seed, energy, character)` renders one; `say()` accepts state names too. The
gestures are the existing blocks and voices, unchanged, plus a few small
helpers in `compose.py` made of the same notes (`_note`, `_notes`, `_slide`,
`_trill`, `_pip`, `_low`, `_aah`, `_sigh`, `_buzz_note`).


## Addendum 2026-11-26 (b): scores, the walking sound, and no audio in the repository

**Policy.** On the owner's decision (taken after legal advice) the repository
ships *plans* and no audio: recipes, scores and tools. All WAVs - including the
ones that used to live in `samples/` - are rendered locally with
`python3 cli.py --samples`; `samples/` is git-ignored and `docs/samples.sha256`
lists the checksums of the reference set. The earlier anti-goal ("no traced
copies of specific phrases") is replaced by: no audio, of any kind, in the
repository.

**Scores.** `tools/transcribe.py` writes a recording down as a score: every
clear spectral line (up to 16 per frame, down to -40 dB) becomes a note with a
pitch curve and a loudness curve; many strong lines side by side in 1.1-3.3 kHz
become a buzzing block (centre, buzz rate); a cloud of lines in 3.4-5.2 kHz
becomes a stretch of rough chatter. `droid_voice/exact_scores.json` holds the
46 scores made from the clean reference clips; `droid_voice.exact(name)` plays
one with the ordinary voices and finishing. These are the "exact" phrases the
owner judged "pretty much exact" by ear.

**The walking sound** (`droid_voice/walk.py`). Measured from a very noisy
recording by stacking about 60 walking cycles (fold the spectrogram modulo the
cycle length found by autocorrelating the 0.6-3 kHz envelope; median per phase;
subtract the 15th percentile per frequency). Three stretches agreed: partials
at 668, 1098, 1550, 2218 and 345 Hz (0, -3, -8, -4, -10 dB); the pitch climbs
from 0.89 x over ~120 ms, holds ~100 ms; the other foot 4 % higher and softer;
cycle 0.72 s at normal pace, 0.90 s slow, 0.50 s fast, with the main partial
moving only from ~650 to ~700 Hz. First version sounded dull to the owner
("the higher notes that give it a head-bobbing feel are missing"); normalising
each frequency by its own median over the cycle then showed a bright accent
setting in as the whine peaks and outlasting it by ~0.1 s: 2.6-4.8 kHz at
-7 to -9 dB against the whine, 4.8-6.2 kHz at -10 (with a line near 5.6 kHz),
6.2-8 kHz at -14, 8-10 kHz at -19 to -23. It is built as shaped noise plus a
note at 8.3 x the main partial, scaled by the `air` knob. A steady ~11 kHz
line in the recording was taken for an artefact and left out.


## Addendum 2026-11-26 (c): the motor bed and turning

Two more things found in the walking recording after the owner missed "the
motor-electrical hum" and noticed that turning sounds different.

**The bed.** Between the steps the sound never drops to the ambient level:
with the ambient spectrum of a quiet stretch removed, the steady part of the
walking cycle carries 7-11 dB less energy (500 Hz - 8 kHz) than the loud part
of a step, spread evenly from 500 Hz to 3 kHz and about 12 dB lower from 3 to
8 kHz, with faint steady lines near 610, 996 and 1755 Hz. No regular loudness
flutter was found in it. `walk.bed()` is shaped noise plus those three tones.

**Turning.** While the robot turns on the spot there are no accented steps:
the whine runs continuously at its resting pitch with lines near 600, 735,
970-996, 1265-1308, 2350-2590, 3960-3995 and 5550-5880 Hz that waver by a few
percent, its loudness swelling irregularly with a weak 0.33 s rhythm, over a
bed about 4 dB stronger than when walking. `walk.turn()` builds that.

*Correction, same day:* the "bed" was wrong. By ear it was the room's ambient
noise ("sounds like a vacuum"): a quiet stretch elsewhere in the recording is
not a valid reference for the noise during walking. `bed()` now keeps only the
three wavering tones - the warble that belongs to the walk - and no noise.

*Second correction:* the three steady tones kept as a "warble" were also wrong
by ear - a constant ringing. Nothing sounds between the steps now, and nothing
under the turning whine; `bed()` is gone. Only the step sounds are the robot.

*Turning, corrected by ear:* it is the walking sound with the first part of
each step (the quiet climb in pitch) cut off - `turn_step()`. The
continuous-whine recipe above is withdrawn.
