#!/usr/bin/env python3
"""
transcribe.py - turn recordings into scores the synthesizer can play.

    python3 tools/transcribe.py /path/to/folder/of/wavs        # your own recordings

For every WAV (up to 6 s) it writes down *what is played*: every clear line of
sound as a note with its pitch curve and loudness curve, every buzzing block
(many lines side by side between 1.1 and 3.3 kHz), and the rough high cloud of
chatter (3.4-5.2 kHz). The result goes into droid_voice/exact_scores.json under
the file's name; `python3 cli.py --exact NAME` then plays that score with the
synthesizer's own voices. No audio is stored - a score is a list of numbers.

This is how the scores that ship with the project were made. The recordings
they were made from are not part of the project. Clicks, noise and anything
quieter than about -40 dB are not written down.
"""
import glob
import json
import os
import sys
import wave
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from droid_voice.dsp import SR                              # noqa: E402
from droid_voice.exact import SCORES_FILE                   # noqa: E402

NFFT, WIN, HOP = 4096, 1024, 128
FLOOR_DB = -40.0            # quieter than this (against the clip's loudest line) is not played
MIN_NOTE_MS, GAP_MS = 22.0, 14.0


def load(path):
    with wave.open(path) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float).reshape(-1, ch).mean(1) / 32768.0
    if sr != SR:
        x = np.interp(np.arange(0.0, len(x) - 1, sr / SR), np.arange(len(x)), x)
    return x


def stft(x):
    x = np.concatenate([np.zeros(WIN // 2), x, np.zeros(WIN)])
    starts = np.arange(0, len(x) - WIN, HOP)
    frames = x[starts[:, None] + np.arange(WIN)[None, :]] * np.hanning(WIN)
    return np.abs(np.fft.rfft(frames, NFFT, axis=1)), np.fft.rfftfreq(NFFT, 1.0 / SR)


def runs(mask, min_len, max_gap):
    """[(start, end), ...] of True stretches, small gaps closed, short ones dropped."""
    out, start, last = [], None, None
    for i, on in enumerate(mask):
        if on:
            if start is None:
                start = i
            elif i - last > max_gap:
                out.append((start, last + 1))
                start = i
            last = i
    if start is not None:
        out.append((start, last + 1))
    return [(a, b) for a, b in out if b - a >= min_len]


def smooth(a, k=5):
    pad = np.pad(a, k // 2, mode="edge")
    return np.median(pad[np.arange(len(a))[:, None] + np.arange(k)[None, :]], axis=1)


def transcribe(x):
    """-> (list of events (kind, start sample, dict), loudest line)."""
    M, f = stft(x)
    T = M.shape[0]
    ms = HOP * 1000.0 / SR
    df = f[1] - f[0]
    events = []
    ref = max(M[:, (f >= 140) & (f <= 5600)].max(), 1e-9)
    floor = ref * 10 ** (FLOOR_DB / 20.0)

    def cloud(lo, hi, min_lines, level_db):
        """Frames in which lo..hi Hz holds many strong lines side by side."""
        k = (f >= lo) & (f <= hi)
        Mb = M[:, k]
        top = Mb.max(1, keepdims=True) + 1e-12
        pk = (Mb[:, 1:-1] > Mb[:, :-2]) & (Mb[:, 1:-1] >= Mb[:, 2:]) & (Mb[:, 1:-1] > top * 0.25)
        amp = np.sqrt((Mb ** 2).sum(1))
        return (pk.sum(1) >= min_lines) & (amp > 3.0 * ref * 10 ** (level_db / 20.0)), amp, pk, k

    # 1. buzzing blocks: many strong lines side by side between 1.1 and 3.3 kHz
    block, amp_block, pk, k = cloud(1100, 3300, 6, -22.0)
    in_block = np.zeros(T, bool)
    for a, b in runs(block, int(45.0 / ms), int(10.0 / ms)):
        in_block[a:b] = True
        P = (M[a:b][:, k] ** 2).sum(0)
        centre = float((f[k] * P).sum() / P.sum())
        idx = np.nonzero(pk[a:b].sum(0) > (b - a) * 0.4)[0]
        gaps = np.diff(f[k][1:-1][idx]) if len(idx) > 3 else np.array([150.0])
        gaps = gaps[(gaps > 90) & (gaps < 220)]
        events.append(("block", a * HOP, dict(ms=(b - a) * ms, centre=centre, amp=float(np.median(amp_block[a:b])),
                                               mod=float(np.median(gaps)) if len(gaps) else 150.0)))
    # 2. the rough high whistle of the chatter voice: a cloud of lines between 3.4 and 5.2 kHz
    rough, amp_rough, _, k = cloud(3400, 5200, 4, -26.0)
    in_rough = np.zeros(T, bool)
    for a, b in runs(rough & ~in_block, int(30.0 / ms), int(10.0 / ms)):
        in_rough[a:b] = True
        P = M[a:b][:, k] ** 2
        hz = smooth((f[k][None, :] * P).sum(1) / P.sum(1), 9)
        pos = np.linspace(0.0, 1.0, b - a)
        env = amp_rough[a:b] / max(amp_rough[a:b].max(), 1e-12)
        events.append(("chatter", a * HOP, dict(ms=(b - a) * ms, points=list(zip(pos[::4], hz[::4])) + [(1.0, float(hz[-1]))],
                                                 amp=float(amp_rough[a:b].max()) * 0.7, shape=(pos, smooth(env)))))
    # 3. everything else: follow every clear line from frame to frame
    lo_bin, hi_bin = int(140 / df), int(10500 / df)
    live, done = [], []                                   # a track = [start frame, [hz...], [amp...], frames missed]
    for t in range(T):
        m = M[t]
        c = np.nonzero((m[lo_bin + 1:hi_bin - 1] > m[lo_bin:hi_bin - 2]) & (m[lo_bin + 1:hi_bin - 1] >= m[lo_bin + 2:hi_bin])
                       & (m[lo_bin + 1:hi_bin - 1] > floor))[0] + lo_bin + 1
        c = c[np.argsort(m[c])[::-1][:16]]
        found = []
        for i in c:
            bend = 0.5 * (m[i - 1] - m[i + 1]) / (m[i - 1] - 2 * m[i] + m[i + 1] - 1e-12)
            hz = (i + float(np.clip(bend, -1, 1))) * df
            if in_block[t] and (1000 < hz < 3400 or hz > 6000):
                continue                                  # the block recipe plays these
            if in_rough[t] and 3300 < hz < 5300:
                continue
            found.append((hz, float(np.sqrt((m[i - 3:i + 4] ** 2).sum()))))
        used = set()
        for tr in live:
            last = tr[1][-1]
            best = min(((abs(np.log(hz / last)), n) for n, (hz, _) in enumerate(found) if n not in used), default=(9, -1))
            if best[0] < 0.06:
                used.add(best[1])
                tr[1].append(found[best[1]][0]); tr[2].append(found[best[1]][1]); tr[3] = 0
            else:
                tr[1].append(last); tr[2].append(0.0); tr[3] += 1
        for tr in [tr for tr in live if tr[3] > 2]:
            live.remove(tr); done.append(tr)
        live += [[t, [hz], [a], 0] for n, (hz, a) in enumerate(found) if n not in used]
    for t0, hz, amp, missed in done + live:
        hz, amp = np.array(hz[:len(hz) - missed]), np.array(amp[:len(amp) - missed])
        if len(hz) * ms < MIN_NOTE_MS:
            continue
        h = smooth(hz)
        pos = np.linspace(0.0, 1.0, len(h))
        step = max(1, int(8.0 / ms))
        events.append(("pure", t0 * HOP, dict(ms=len(h) * ms, points=list(zip(pos[::step], h[::step])) + [(1.0, float(h[-1]))],
                                               amp=float(amp.max()), shape=(pos, smooth(amp / max(amp.max(), 1e-12))),
                                               low=float(np.median(h)) < 850.0)))
    return events, ref


def _thin(pos, values, keep=4):
    """Fewer points, rounded: a score should be small and readable."""
    idx = sorted(set(list(range(0, len(pos), keep)) + [len(pos) - 1]))
    return [[round(float(pos[i]), 4), round(float(values[i]), 4)] for i in idx]


def score(path):
    """One recording -> its score (a plain dict of numbers)."""
    x = load(path)
    events, loudest = transcribe(x)
    top = max([e[2]["amp"] for e in events] + [loudest, 1e-9])
    out = []
    for kind, at, p in sorted(events, key=lambda e: e[1]):
        e = {"kind": kind, "at_ms": round(at * 1000.0 / SR, 2), "ms": round(p["ms"], 2), "level": round(min(1.0, p["amp"] / top), 4)}
        if kind == "block":
            e.update(centre_hz=round(p["centre"], 1), buzz_hz=round(p["mod"], 1))
        else:
            e["pitch"] = [[round(float(u), 4), round(float(hz), 1)] for u, hz in p["points"]]
            e["loudness"] = _thin(*p["shape"])
        out.append(e)
    return {"seed": zlib.crc32(os.path.basename(path).encode()), "seconds": round(len(x) / SR, 3), "events": out}


def main(args):
    files = []
    for a in args:
        files += sorted(glob.glob(os.path.join(a, "*.wav"))) if os.path.isdir(a) else [a]
    if not files:
        sys.exit("give a folder of WAVs (or single files)")
    try:
        with open(SCORES_FILE) as f:
            scores = json.load(f)
    except (OSError, ValueError):
        scores = {}
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        with wave.open(path) as w:
            if w.getnframes() / w.getframerate() > 6.0:
                print(f"skip {name} (longer than 6 s)")
                continue
        scores[name] = score(path)
        kinds = [e["kind"] for e in scores[name]["events"]]
        print(f"{name:34s} notes {kinds.count('pure'):3d}  chatter {kinds.count('chatter'):2d}  blocks {kinds.count('block'):2d}")
    with open(SCORES_FILE, "w") as f:
        json.dump(dict(sorted(scores.items())), f, separators=(",", ":"))
        f.write("\n")
    print(f"-> {SCORES_FILE}  ({len(scores)} scores)")


if __name__ == "__main__":
    main(sys.argv[1:])
