"""
Standalone tests for the droid voice browser UI server (no pytest, no browser).

Run:  python3 tests/test_ui.py
"""
import json
import os
import tempfile
import threading
import urllib.error
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ui  # noqa: E402


def _server():
    server = ui.make_server(0)                      # port 0 = any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(url, data):
    req = urllib.request.Request(url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_parse_request_validates_everything():
    kind, name, seed, energy, character = ui.parse_request(
        {"kind": "mood", "name": "happy", "seed": "7", "energy": "0.734", "grit": "9", "life": "abc"})
    assert (kind, name, seed, energy) == ("mood", "happy", 7, 0.73)
    assert character["grit"] == 2.0 and character["life"] == 1.0          # clamped / fallen back
    for bad in ({"kind": "x", "name": "happy"}, {"name": "nope"}, {"name": "happy", "seed": "-1"},
                {"name": "happy", "seed": "1.5"}, {"name": "happy", "seed": str(ui.MAX_SEED + 1)},
                {"name": "happy", "energy": "nan"}, {"kind": "block", "name": "happy"},
                {"name": ["happy"]}, {"name": "happy", "seed": 1.9}, {"name": "happy", "seed": True},
                {"name": "happy", "seed": float("inf")}, {"name": "happy", "seed": "1e999"}):
        try:
            ui.parse_request(bad)
        except ui.BadRequest:
            continue
        raise AssertionError(f"accepted {bad}")


def test_render_payload_matches_the_command_line_tool():
    p = ui.render_payload("mood", "yes", 3, 0.5, ui.cli.builtin_character())
    assert p["file"] == "yes_e050_s3.wav" and p["seconds"] > 0.1
    assert len(ui.base64.b64decode(p["spec"]["px"])) == p["spec"]["w"] * p["spec"]["h"]
    wav = ui.base64.b64decode(p["wav"])
    assert wav[:4] == b"RIFF" and wav[44:] == ui.dv.to_int16(ui.dv.say("yes", 3, 0.5)).tobytes()
    custom = dict(ui.cli.builtin_character(), grit=1.5)
    assert ui.render_payload("block", "bell", 2, 0.5, custom)["file"] == "block_bell_s2_L100G150T100W100R000B100A100.wav"


def test_spectrogram_survives_very_short_audio():
    w, h, px = ui.spectrogram(ui.np.zeros(10))
    assert w >= 1 and len(px) == w * h


def test_keep_writes_the_named_file_and_lists_it():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "new", "folder")
        file = ui.keep("mood", "no", 4, 0.5, ui.cli.builtin_character(), out)
        assert file == "no_e050_s4.wav" and os.path.getsize(os.path.join(out, file)) > 1000
        open(os.path.join(out, "notes.txt"), "w").close()
        assert ui.kept_files(out) == [file]
        assert ui.kept_files(os.path.join(d, "missing")) == []


def test_saved_character_round_trips_and_bad_files_fall_back():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "character.json")
        assert ui.cli.saved_character(path) == ui.cli.builtin_character()
        ui.cli.save_character({"grit": 1.4, "room": 5, "bogus": 1}, path)
        assert ui.cli.saved_character(path) == dict(ui.cli.builtin_character(), grit=1.4, room=1.0)
        with open(path, "w") as f:
            f.write("{not json")
        assert ui.cli.saved_character(path) == ui.cli.builtin_character()
        with open(path, "w") as f:
            f.write("[1, 2]")
        assert ui.cli.saved_character(path) == ui.cli.builtin_character()


def test_server_serves_page_meta_and_renders():
    server, base = _server()
    try:
        code, body = _get(base + "/")
        assert code == 200 and b"Droid" in body
        code, body = _get(base + "/api/meta")
        meta = json.loads(body)
        assert code == 200 and "happy" in meta["moods"] and "bell" in meta["blocks"]
        assert [k["name"] for k in meta["knobs"]] == list(ui.dv.KNOBS)
        code, body = _get(base + "/api/render?kind=mood&name=alert&seed=1")
        assert code == 200 and json.loads(body)["file"] == "alert_e050_s1.wav"
    finally:
        server.shutdown()
        server.server_close()


def test_server_refuses_bad_input_foreign_hosts_and_path_tricks():
    server, base = _server()
    try:
        assert _get(base + "/api/render?kind=mood&name=nope")[0] == 400
        assert _get(base + "/api/render?kind=mood&name=happy&seed=x")[0] == 400
        assert _get(base + "/api/meta", {"Host": "evil.example"})[0] == 403
        assert _get(base + "/api/meta", {"Origin": "http://evil.example"})[0] == 403
        assert _get(base + "/api/render?kind=mood&name=yes", {"Sec-Fetch-Site": "cross-site"})[0] == 403
        assert _get(base + "/out/..%2Fui.py")[0] == 404
        assert _get(base + "/out/../ui.py")[0] == 404
        assert _get(base + "/nothing")[0] == 404
        assert _post(base + "/api/keep", {"kind": "mood", "name": "nope"})[0] == 400
        assert _post(base + "/api/nothing", {})[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_keep_and_save_voice_over_http():
    server, base = _server()
    old_out, old_file = ui.OUT_DIR, ui.cli.CHARACTER_FILE
    try:
        with tempfile.TemporaryDirectory() as d:
            ui.OUT_DIR = os.path.join(d, "out")
            ui.cli.CHARACTER_FILE = os.path.join(d, "voice.json")
            code, r = _post(base + "/api/keep", {"kind": "mood", "name": "yes", "seed": 2, "energy": 0.5, "grit": 1.5})
            assert code == 200 and r["file"] == "yes_e050_s2_L100G150T100W100R000B100A100.wav" and r["files"] == [r["file"]]
            code, wav = _get(base + "/out/" + r["file"])
            assert code == 200 and wav[:4] == b"RIFF"
            assert json.loads(_get(base + "/api/kept")[1])["files"] == [r["file"]]
            code, r = _post(base + "/api/character", {"grit": 1.5, "room": 0.2})
            assert code == 200 and r["character"]["grit"] == 1.5 and r["character"]["room"] == 0.2
            assert ui.cli.saved_character(ui.cli.CHARACTER_FILE)["grit"] == 1.5
    finally:
        ui.OUT_DIR, ui.cli.CHARACTER_FILE = old_out, old_file
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\nAll {len(tests)} droid_voice UI tests passed.")
