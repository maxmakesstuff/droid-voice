# droid-voice

A synthesizer for a small robot's own droid language: chatter, whistles, beatbox
boops, chirps, bell calls, purrs and hoots, strung together into utterances by
mood. Every run can produce a sound nobody has heard before, and it is still
recognisably the same creature.

It was built for the [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini),
a BDX-style walking duck, but it is plain Python: it runs on any laptop and
needs only Python 3.9+ and numpy. Every sound is synthesized from scratch -
nothing is sampled.

**No audio files are shipped - you render them yourself.** One command builds
the whole set (about 470 WAVs, 55 MB, a minute or two):

```bash
pip install numpy
python3 cli.py --samples
```

That fills `samples/` with: `library/` (a phrase for every state a robot can be
in: 54 states, five takes each), `phrases/` (the simpler mood phrases),
`single_sounds/` (every building block), `scanner/` (the scanner-lamp hum),
`exact/` (phrases written down note by note, see "Scores") and `walk/` (the
walking sound). `samples/` is git-ignored; `docs/samples.sha256` lists the
checksums of the reference set.

## The easy way: the UI

```bash
pip install numpy
python3 ui.py          # opens http://127.0.0.1:8765 in your browser
```

Pick a mood (or a single building block), press **Play**, press **New sound**
until you hear one you like, and **Keep** it - it lands in `samples/` as a WAV. The
sliders on the right change the voice's character (see below); the phrase stays
the same while you move them, so you hear only your change. **Compare: old clean
voice** plays the same phrase with all character switched off. **Save as my
voice** makes your slider values the starting point for the command-line tool
too. Keys: space = play, N = new sound, K = keep, O = old voice.

The UI only listens on your own computer. Stop it with Ctrl+C.

## The command line

```bash
python3 cli.py --samples                       # everything, sorted into folders under samples/
python3 cli.py --all                           # a small starter set (3 of every mood, every block)
python3 cli.py --mood happy --count 5 --play   # five new happy utterances, played as they are made
python3 cli.py --mood excited --energy 0.9 --play
python3 cli.py --state excited --count 5 --play # lively phrases for a robot state
python3 cli.py --library                       # the whole library: 5 takes of every state
python3 cli.py --block chatter --play          # one building block on its own
python3 cli.py --list
```

Files land in `samples/` (git-ignored) unless you pass `--out`. The name says how
to make the file again: `happy_e050_s3.wav` is
`--mood happy --energy 0.5 --seed 3`. Without `--seed` you get random seeds
(`--all` always starts at seed 1, so the starter set is the same every time).
Energy is rounded to two decimals; it applies to moods, not to single blocks.
Output is mono, 16-bit, 44.1 kHz WAV.

## States: a phrase for every situation

The composer (`droid_voice/compose.py`) builds short, lively phrases the way
droids talk: several things sound at once, one sound hands over to the next,
the phrase leans upward or downward, one moment is the loud one, and it ends on
a punchline. Each state has its own pools of gestures, so `--state joy` always
sounds joyful but never the same twice.

| State | Meaning |
|---|---|
| `greet` | hello there! |
| `goodbye` | bye-bye |
| `call` | hey, over here! |
| `thanks` | thank you |
| `sorry` | oh, sorry |
| `love` | being petted |
| `tickled` | giggling |
| `joy` | happy |
| `excited` | can hardly sit still |
| `proud` | look what I did |
| `celebrate` | hooray! |
| `laugh` | laughing |
| `amazed` | whoa! |
| `playful` | come on, play! |
| `content` | all is well |
| `sing` | humming a tune |
| `curious` | what is that? |
| `question` | asking |
| `confused` | huh? |
| `thinking` | working on it |
| `searching` | looking around |
| `found` | there it is! |
| `listening` | I'm listening |
| `yes` | yes! |
| `no` | no |
| `ok` | got it |
| `done` | finished! |
| `error` | that did not work |
| `sad` | sad |
| `worried` | uh-oh |
| `scared` | frightened |
| `startled` | eek! |
| `angry` | cross |
| `grumpy` | grumbling |
| `annoyed` | oh come on |
| `impatient` | hurry up |
| `bored` | nothing to do |
| `shy` | bashful |
| `ouch` | that hurt |
| `dizzy` | after a tumble |
| `wake` | waking up |
| `sleepy` | tired |
| `yawn` | yawning |
| `sleep` | good night |
| `power_on` | starting up |
| `power_off` | shutting down |
| `low_battery` | running out of power |
| `lifted` | picked up |
| `put_down` | back on the ground |
| `walking` | on the move |
| `effort` | pushing hard |
| `alert` | attention! |
| `scan` | scanning |
| `chatter` | just talking |

`--energy` works as for moods. File names start with `state_`:
`state_joy_e050_s3.wav` is `--state joy --energy 0.5 --seed 3`.

## Moods

The moods are the simpler, earlier phrases: two or three building blocks in a row.

| Mood | What you hear |
|---|---|
| `happy` | chatter with bright accents, often a chirp at the end |
| `hello` | a bell call, then a little chatter |
| `curious` | short chatter or a word, ending in a rising question |
| `excited` | sweep, fast chatter, chirps, a rising run of beeps |
| `sad` | slow falling notes with a slight wobble |
| `beatbox` | boop-bip rhythm with chirps on top |
| `alert` | one or two sharp rising sounds |
| `yes` / `no` | two quick rising notes / two falling notes |
| `whistle` | the whistled signature phrase ("di-di-di wheeEE-oh"), sometimes after a "whee" |
| `trot` | galloping low notes with a "whee" over them, then the whistled phrase |
| `grumble` | a rough purr, then a short whistled remark or a low hoot |
| `babble` | rough, buzzing talk with a small whistle on top, closed by a hoot |
| `scan` | sonar pings, then three climbing notes |
| `angry` | quick rising flicks into a buzzing low note, then a rattle or a clipped whistle |
| `bored` | a long "peeew" that peters out in a stutter, or a held, hollow "aaah" |
| `worried` | a sinking "oooh", or a high note that tumbles down a staircase |
| `amazed` | one long "woooOOOooow" |
| `cheer` | "pi-BRRT pi-BRRT": buzzing blocks under bright notes, then a "whee" or a few "tok"s |
| `play` | a buzz, a hoot and one or two swoops |

`--energy` runs from 0 (calm) to 1 (lively); 0.5 is the neutral voice. It
changes the phrasing: tempo, number of syllables, how often accents and chirps
happen, and a small overall pitch shift (at most 1.5 semitones either way).

## Character

Seven knobs shape *how* the voice sounds without changing *what* it says. For most knobs 1 is the tuned voice and 0 switches that trait off (all at 0 is
a perfectly clean, rather lifeless synthesizer); `--warmth` is tuned to 0.4 and
`--room` to 0.07, the values measured on the original voice.

| Knob | Range | What it does |
|---|---|---|
| `--life` | 0-2 | pitch wobble and loudness wander inside every note |
| `--grit` | 0-2 | loudness flutter, and overtones that bloom when it gets loud |
| `--legato` | 0-2 | how much notes ring into each other |
| `--warmth` | 0-2 | rounds off the highs, a little more body |
| `--room` | 0-1 | a small room around the voice: notes ring on softly (0 = completely dry) |
| `--body` | 0-2 | the low second voice that hums along under the whistles |
| `--air` | 0-2 | the fine shimmer high above the buzzing sounds (8-10 kHz) |

```bash
python3 cli.py --mood happy --seed 3 --grit 1.5 --room 0.3
```

A character that differs from the built-in one is added to the file name
(`happy_e050_s3_L100G150T100W100R030B100A100.wav`: Life, Grit, legaTo, Warmth,
Room, Body, Air in hundredths), so the name still says how to make the file again. If
`character.json` exists in this folder (the UI's "Save as my voice" writes it),
the command-line tool starts from those values; delete the file to go back to
the built-in voice. That file is your personal setting and is git-ignored.

## Building blocks

`chatter`, `glide`, `word`, `question`, `boopbip`, `chirp`, `bell`, `sweep`,
`tune`, `arch`, `hoot`, `ping`, `gallop`, `purr`, `babble`, `stairs`, `scanner`,
`burr`, `sing`, `moan`, `wow`, `swoop`, `pew`, `tumble`, `zips`, `ticks`, `rattle`,
`warble`, `wawa`, `fanfare`, `fan`, `growl`, `drone`.
Their recipes are in `droid_voice/blocks.py`; the numbers behind them are
explained in [`docs/design.md`](docs/design.md). They were tuned by ear, so
change them by listening, not by reasoning.

## Scores: phrases written down note by note

`droid_voice/exact_scores.json` holds 46 phrases as scores: for each one a list
of notes with pitch and loudness curves, buzzing blocks and stretches of rough
chatter, with their start times. It contains numbers only, no audio.

```bash
python3 cli.py --exact happy_010 --play     # play one score
python3 cli.py --exact all                  # all of them, into samples/exact/
```

The synthesizer plays a score with its own voices (the same notes, low second
voice, buzzing block and finishing as everything else). The scores that ship
were written down from reference recordings with `tools/transcribe.py`; those
recordings are not part of this project. You can transcribe recordings of your
own the same way: `python3 tools/transcribe.py my_folder/`.

## The walking sound

A short motor whine per step with a bright accent, alternating between the two
feet (`droid_voice/walk.py` explains what was measured).

```bash
python3 cli.py --walk                 # walk loops at four paces, single steps, a turning loop
                                      # and the motor bed, into samples/walk/
python3 cli.py --walk-loop 320        # one seamless loop at 320 ms per step
```

Walking faster does not speed the sound up like a tape: the steps come closer
together and get shorter, the pitch hardly moves. On a robot the best result
comes from the single steps (`droid_voice.walk_step(side)`), one triggered at
each foot contact - sound and feet then stay together at any speed - with the
soft warble that stays on between the steps (`droid_voice.motor_bed_loop()`)
looping underneath while the robot moves. Turning on the spot has its own
sound, one continuous wavering whine: `droid_voice.turn_loop()`.

## How the voice is made

Two ideas carry most of the sound. First, the rich notes are *two tones, one
bending the other* very fast (FM synthesis): shaken gently a note sounds like a
hollow "aah", shaken hard it spreads into a buzzing block. Second, under every
whistled note a *low second voice* hums along about three octaves below - that
is what makes the voice sound full rather than thin. On top of that nothing is
ever steady: pitch wanders, loudness swells and sags, notes ring into each other.

## The scanner hum

`scanner` is the steady, shimmering hum of a scanner lamp: a stack of high
tones that all buzz 70 times a second, a slow swell, and a small blip a little
more than twice a second. `--block scanner` gives a short version with a
beginning and an end, for listening. For a robot, write a seamless loop - the
end runs into the start, with no silence or fade at either end:

```bash
python3 cli.py --scanner-loop 6            # scanner_loop_6s_s1.wav
```

`--seed` picks a different take, the character knobs work as usual (the room
knob is ignored, an echo would spill over the loop point).

## Putting a sound on a duck

Copy the WAVs you like into the runtime's `mini_bdx_runtime/assets/` folder and
deploy as usual. Note that the `B` button plays a random WAV from that folder,
so everything you put there joins the rotation.

## Using it from Python

```python
import droid_voice            # with this folder on the Python path

audio = droid_voice.express("greet", seed=7)             # a lively phrase for a robot state
audio = droid_voice.say("curious", seed=4, energy=0.7)   # numpy float array at droid_voice.SR
audio = droid_voice.say("curious", seed=4, character={"grit": 1.4})   # optional character knobs
droid_voice.write_wav("curious.wav", audio)
pcm = droid_voice.to_int16(audio)                        # e.g. for pygame.mixer.Sound(buffer=pcm)
loop = droid_voice.scanner_loop(6.0, seed=1)             # seamless scanner hum
audio = droid_voice.exact("happy_010")                   # a written-down phrase (score)
loop = droid_voice.walk_loop(360, cycles=4, seed=1)      # seamless walking loop, 360 ms per step
step = droid_voice.walk_step(0, seed=5)                  # one single step (0 = left, 1 = right)
```

The synthesizer has no hardware imports and renders one utterance at a time, so
the same code can run on the robot. `python3 cli.py --bench` prints the render
speed; run it on a Raspberry Pi to see whether live rendering is feasible there.

## Tests

```bash
python3 tests/test_droid_voice.py     # the synthesizer (takes a few minutes)
python3 tests/test_cli.py
python3 tests/test_ui.py
```

No pytest needed; each file runs on its own.

## One rule: no audio in this repository

The repository contains recipes, scores and tools - plans for building sounds -
and no audio at all, neither recordings of anybody's robots nor rendered WAVs.
Everything you hear is generated on your own machine. Please keep it that way:
do not add recordings (or slices of them) to this repo. Reference recordings
are for measuring and listening and stay outside it.
