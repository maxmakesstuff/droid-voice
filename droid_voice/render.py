"""Turn a rendered phrase into finished audio and WAV files."""
import wave

import numpy as np

from .dsp import SR, n

PEAK = 0.708          # about -3 dBFS
LEAD_MS, TAIL_MS, FADE_MS = 40.0, 80.0, 3.0


def warm(y, amount):
    """Round off the highs: from 2.5 kHz upward the level falls by `amount` x 2.5 dB
    per octave, and a broad +`amount` x 1.5 dB lift sits around 500 Hz for body."""
    if amount <= 0.0 or len(y) < 16:
        return y
    L = 1 << int(np.ceil(np.log2(len(y) + 2048)))  # a round length keeps the transform fast; the
                                                   # spare room stops the end leaking into the start
    Y = np.fft.rfft(y, L)
    f = np.fft.rfftfreq(L, 1.0 / SR)
    db = -2.5 * amount * np.log2(np.maximum(f, 2500.0) / 2500.0)
    db += 1.5 * amount * np.exp(-0.5 * (np.log2(np.maximum(f, 20.0) / 500.0) / 0.9) ** 2)
    return np.fft.irfft(Y * 10.0 ** (db / 20.0), L)[:len(y)]


_ROOM_SECONDS = 0.30         # the tail is always this long, whatever is played


def room(y, amount):
    """Put the voice in a small room: a short, soft wash of reflections (the same
    room every time). `amount` 1 is clearly audible; 0 leaves the sound dry."""
    if amount <= 0.0 or len(y) < 16:
        return y
    r = np.random.default_rng(20261124)
    M = int(SR * _ROOM_SECONDS)
    t = np.arange(M) / SR
    ir = r.normal(0.0, 1.0, M) * np.exp(-t / 0.062)      # measured: the ringing falls ~14 dB per 100 ms
    ir[:int(SR * 0.006)] = 0.0                       # the first reflection arrives after 6 ms
    ir = np.convolve(ir, np.ones(6) / 6.0, mode="same")   # reflections are duller than the voice
    ir /= np.sqrt((ir ** 2).sum())
    L = 1 << int(np.ceil(np.log2(len(y) + M)))
    wet = np.fft.irfft(np.fft.rfft(y, L) * np.fft.rfft(ir, L), L)[:len(y) + M]
    out = np.zeros(len(y) + M)
    out[:len(y)] = y
    return out + 0.35 * amount * wet


def finish(y, warmth=0.0, room_amount=0.0):
    """Shape the tone (`warmth`, `room_amount`), fade the ends, normalise the
    peak to about -3 dBFS and pad with a little silence so playback never
    starts or stops on a click."""
    y = np.asarray(y, dtype=np.float64).copy()
    y = room(warm(y, warmth), room_amount)
    f = min(n(FADE_MS), len(y) // 2)
    if f:
        ramp = np.linspace(0.0, 1.0, f)
        y[:f] *= ramp
        y[len(y) - f:] *= ramp[::-1]
    peak = np.abs(y).max() if len(y) else 0.0
    if peak > 0.0:
        y *= PEAK / peak
    return np.concatenate([np.zeros(n(LEAD_MS)), y, np.zeros(n(TAIL_MS))])


def transpose(y, semitones):
    """Shift the whole utterance in pitch by resampling (it gets slightly
    shorter when raised). Keeps every internal pitch ratio intact."""
    if semitones == 0.0 or len(y) < 2:
        return y
    factor = 2.0 ** (semitones / 12.0)
    return np.interp(np.arange(0.0, len(y) - 1, factor), np.arange(len(y)), y)


def to_int16(y):
    return (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")


def write_wav(path, y):
    """Mono, 16-bit, dsp.SR - the format of the existing robot assets."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(to_int16(y).tobytes())
