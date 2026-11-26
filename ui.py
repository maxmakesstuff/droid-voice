#!/usr/bin/env python3
"""
ui.py - a small browser workbench for the droid voice.

    python3 ui.py            # opens http://127.0.0.1:8765 in your browser
    python3 ui.py --port 9000 --no-browser

Pick a mood, move the character sliders, listen, keep what you like. Kept
sounds land in out/ under the same names the command-line
tool uses. Standard library + numpy only; it listens on this computer only.
"""
import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


sys.path.insert(0, HERE)
import cli  # noqa: E402  (the command-line tool: file naming, saved character)

dv = cli.dv
OUT_DIR = cli.DEFAULT_OUT
PAGE = os.path.join(HERE, "ui.html")
DEFAULT_PORT = 8765
MAX_SEED = 999_999
_WAV_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.wav$")
_SPEC_TOP_HZ = 10000.0
_SPEC_RANGE_DB = 70.0


class BadRequest(ValueError):
    pass


def parse_request(q):
    """Query/body values -> (kind, name, seed, energy, character). Everything is
    validated here so nothing odd reaches the synthesizer or a file name."""
    kind = q.get("kind", "mood")
    name = q.get("name", "")
    if kind not in ("mood", "block", "state"):
        raise BadRequest("kind must be 'mood', 'state' or 'block'")
    table = {"mood": dv.MOODS, "state": dv.STATES, "block": dv.BLOCKS}[kind]
    if not isinstance(name, str) or name not in table:
        raise BadRequest(f"unknown {kind} '{name}'")
    seed, energy = q.get("seed", 1), q.get("energy", 0.5)
    if isinstance(seed, (bool, float)) or isinstance(energy, bool):      # 1.9 or true is not a sound number
        raise BadRequest("seed must be a whole number and energy a number")
    try:
        seed = int(seed)
        energy = float(energy)
    except (TypeError, ValueError, OverflowError):
        raise BadRequest("seed must be a whole number and energy a number")
    if not 0 <= seed <= MAX_SEED:
        raise BadRequest(f"seed must be between 0 and {MAX_SEED}")
    if energy != energy:
        raise BadRequest("energy must be a number")
    energy = round(min(1.0, max(0.0, energy)) * 100) / 100
    return kind, name, seed, energy, cli.clean_character(q)


def render(kind, name, seed, energy, character):
    if kind == "block":
        return dv.block(name, seed, character)
    if kind == "state":
        return dv.express(name, seed, energy, character)
    return dv.say(name, seed, energy, character)


def wav_bytes(audio):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(dv.SR)
        w.writeframes(dv.to_int16(audio).tobytes())
    return buf.getvalue()


def spectrogram(audio, max_cols=640, n_fft=1024):
    """A picture of the sound: rows are pitch (top = high), columns are time,
    brightness is loudness. Returned as (width, height, bytes 0..255)."""
    if len(audio) < n_fft:
        audio = np.concatenate([audio, np.zeros(n_fft - len(audio))])
    hop = max(64, int(np.ceil((len(audio) - n_fft) / max_cols)) or 64)
    starts = np.arange(0, len(audio) - n_fft + 1, hop)[:max_cols]
    frames = audio[starts[:, None] + np.arange(n_fft)[None, :]] * np.hanning(n_fft)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    rows = int(_SPEC_TOP_HZ / (dv.SR / n_fft))
    db = 20.0 * np.log10(mag[:, :rows] + 1e-9)
    db -= max(db.max(), -60.0) if db.size else 0.0        # (silence stays dark)
    img = np.clip(1.0 + db / _SPEC_RANGE_DB, 0.0, 1.0)
    img = (img.T[::-1] * 255.0).astype(np.uint8)          # (rows, cols), high pitch on top
    return img.shape[1], img.shape[0], img.tobytes()


def render_payload(kind, name, seed, energy, character):
    audio = render(kind, name, seed, energy, character)
    w, h, pixels = spectrogram(audio)
    return {
        "file": cli.file_name(kind, name, seed, energy, character),
        "seconds": round(len(audio) / dv.SR, 2),
        "wav": base64.b64encode(wav_bytes(audio)).decode("ascii"),
        "spec": {"w": w, "h": h, "top_hz": _SPEC_TOP_HZ, "px": base64.b64encode(pixels).decode("ascii")},
        "kind": kind, "name": name, "seed": seed, "energy": energy, "character": character,
    }


def keep(kind, name, seed, energy, character, out_dir=None):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    file = cli.file_name(kind, name, seed, energy, character)
    dv.write_wav(os.path.join(out_dir, file), render(kind, name, seed, energy, character))
    return file


def kept_files(out_dir=None):
    out_dir = out_dir or OUT_DIR
    try:
        names = [f for f in os.listdir(out_dir) if _WAV_NAME.match(f)]
    except OSError:
        return []
    names.sort(key=lambda f: os.path.getmtime(os.path.join(out_dir, f)), reverse=True)
    return names


def meta():
    return {
        "moods": list(dv.MOODS), "states": list(dv.STATES), "blocks": list(dv.BLOCKS),
        "knobs": [{"name": k, "default": d, "min": lo, "max": hi, "what": what}
                  for k, (d, lo, hi, what) in dv.KNOBS.items()],
        "character": cli.saved_character(), "builtin": cli.builtin_character(),
        "out_dir": OUT_DIR, "max_seed": MAX_SEED,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "DroidVoiceUI"

    def log_message(self, fmt, *args):          # keep the terminal quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _local(self):
        """Only answer requests addressed to this computer by its local name -
        stops other web pages from poking the tool through the browser."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        ok_host = host in ("127.0.0.1", "localhost")
        ok_origin = origin is None or urlparse(origin).hostname in ("127.0.0.1", "localhost")
        ok_site = self.headers.get("Sec-Fetch-Site") != "cross-site"      # e.g. an <img> on another page
        if not (ok_host and ok_origin and ok_site):
            self._send(403, {"error": "local use only"})
        return ok_host and ok_origin and ok_site

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if not 0 <= n <= 4096:
            raise BadRequest("request too large")
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            raise BadRequest("not valid JSON")
        if not isinstance(data, dict):
            raise BadRequest("expected an object")
        return data

    def do_GET(self):
        if not self._local():
            return
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                with open(PAGE, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif url.path == "/api/meta":
                self._send(200, meta())
            elif url.path == "/api/render":
                self._send(200, render_payload(*parse_request(q)))
            elif url.path == "/api/kept":
                self._send(200, {"files": kept_files()})
            elif url.path.startswith("/out/"):
                name = url.path[len("/out/"):]
                path = os.path.join(OUT_DIR, name)
                if not _WAV_NAME.match(name) or not os.path.isfile(path):
                    self._send(404, {"error": "no such file"})
                else:
                    with open(path, "rb") as f:
                        self._send(200, f.read(), "audio/wav")
            else:
                self._send(404, {"error": "not found"})
        except BadRequest as e:
            self._send(400, {"error": str(e)})
        except Exception as e:                      # never leave the page waiting on a crash
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        if not self._local():
            return
        try:
            data = self._body()
            if self.path == "/api/keep":
                self._send(200, {"file": keep(*parse_request(data)), "files": kept_files()})
            elif self.path == "/api/character":
                cli.save_character(data)
                self._send(200, {"character": cli.saved_character()})
            elif self.path == "/api/reveal":
                os.makedirs(OUT_DIR, exist_ok=True)
                opener = shutil.which("open") or shutil.which("xdg-open")
                if opener:
                    subprocess.Popen([opener, OUT_DIR])
                self._send(200, {"opened": bool(opener), "out_dir": OUT_DIR})
            else:
                self._send(404, {"error": "not found"})
        except BadRequest as e:
            self._send(400, {"error": str(e)})
        except OSError as e:
            self._send(500, {"error": f"could not write: {e.strerror}"})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


def make_server(port=DEFAULT_PORT):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(port=DEFAULT_PORT, open_browser=True):
    try:
        server = make_server(port)
    except OSError as e:
        print(f"error: cannot use port {port} ({e.strerror}). Is the UI already running? "
              f"Try: python3 ui.py --port {port + 1}", file=sys.stderr)
        sys.exit(2)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"droid voice UI: {url}   (Ctrl+C to stop)")
    print(f"kept sounds go to: {OUT_DIR}")
    if open_browser:
        threading.Timer(0.4, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        server.server_close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Browser workbench for the droid voice.")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    a = ap.parse_args(argv)
    if not 1024 <= a.port <= 65535:
        print("error: --port must be between 1024 and 65535", file=sys.stderr)
        sys.exit(2)
    serve(a.port, not a.no_browser)


if __name__ == "__main__":
    main()
