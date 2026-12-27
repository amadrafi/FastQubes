"""The timer's web server over real HTTP on 127.0.0.1, with the app's models stood in."""

import json
import subprocess
import threading
import urllib.error
import urllib.request

import pytest

from mlcube.analytics.history import SolveHistory
from mlcube.analytics.solve import SolveRecord, TimedMove
from mlcube.web.server import MAX_BODY, TimerServer, _steady, parse_range

from .test_timer_app import SCRAMBLES, _at, _run, _state, make  # noqa: F401 (fixture)


@pytest.fixture
def served(make, tmp_path):  # noqa: F811
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>t</title>")
    (web / "app.js").write_text("console.log(1)")
    app = make()
    app.cube.state = _state(SCRAMBLES[0])
    server = TimerServer(app, web, port=0).start()
    yield app, server.url.rstrip("/")
    server.stop()


def _call(url, method="GET", body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            raw = r.read()
            kind = r.headers.get("Content-Type", "")
            return r.status, (json.loads(raw) if "json" in kind else raw), r.headers
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read() or b"null"), err.headers


def test_page_and_static_files(served):
    app, base = served
    status, body, headers = _call(base + "/")
    assert status == 200 and b"<title>t</title>" in body and "text/html" in headers["Content-Type"]
    status, body, headers = _call(base + "/static/app.js")
    assert status == 200 and body == b"console.log(1)" and "javascript" in headers["Content-Type"]
    assert _call(base + "/static/../index.html")[0] == 404
    assert _call(base + "/static/nothing.js")[0] == 404
    assert _call(base + "/nowhere")[0] == 404


def test_server_listens_on_localhost_only(served):
    app, base = served
    assert base.startswith("http://127.0.0.1:")


def test_other_web_sites_can_neither_read_nor_act(served):
    app, base = served
    port = base.rsplit(":", 1)[1]
    press = {"action": "press"}
    # a name of theirs pointed at 127.0.0.1 (DNS rebinding): the camera, the state, the page
    for path in ("/camera.mjpg", "/api/state", "/"):
        for host in ("evil.example", f"evil.example:{port}", "127.0.0.1", "127.0.0.1:1"):
            assert _call(base + path, headers={"Host": host})[0] == 403
    # their page sends a request without asking first, or shows the camera in an <img>
    for headers in (
        {"Origin": "https://evil.example", "Content-Type": "text/plain"},
        {"Origin": "null"},
        {"Origin": "http://localhost:1"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},  # another port of localhost
    ):
        assert _call(base + "/api/input", "POST", press, headers)[0] == 403
    assert _call(base + "/camera.mjpg", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert app.snapshot()["phase"] == "idle"
    # a link to the page works, and so does the page itself, by either name
    assert _call(base + "/", headers={"Sec-Fetch-Site": "cross-site"})[0] == 200
    for name in ("127.0.0.1", "localhost"):
        own = {"Host": f"{name}:{port}", "Origin": f"http://{name}:{port}"}
        own["Sec-Fetch-Site"] = "same-origin"
        assert _call(base + "/api/state", headers=own)[0] == 200
        assert _call(base + "/api/input", "POST", press, own)[0] == 200
        assert _call(base + "/api/input", "POST", {"action": "escape"}, own)[0] == 200


def test_bad_and_huge_bodies_are_refused(served):
    app, base = served
    for length in ("-1", "x", "1.5"):
        status, body, _ = _call(base + "/api/input", "POST", None, {"Content-Length": length})
        assert status == 400 and "Content-Length" in body["error"]
    huge = {"Content-Length": str(MAX_BODY + 1)}  # refused before any of it is read
    assert _call(base + "/api/settings", "POST", None, huge)[0] == 413


def test_every_answer_has_the_security_headers(served):
    app, base = served
    for path in ("/", "/static/app.js", "/api/state", "/nowhere"):
        headers = _call(base + path)[2]
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
        assert "Python" not in headers["Server"]


def test_state_settings_input_and_scramble(served):
    app, base = served
    status, snap, _ = _call(base + "/api/state")
    assert status == 200 and snap["phase"] == "idle" and snap["scramble"]["text"] == SCRAMBLES[0]
    status, out, _ = _call(base + "/api/settings", "POST", {"hold_time": 0.5})
    assert status == 200 and out["hold_time"] == 0.5
    assert _call(base + "/api/settings")[1]["hold_time"] == 0.5
    assert _call(base + "/api/settings", "POST", {"hold_time": "x"})[0] == 400
    assert _call(base + "/api/settings", "POST", None, {"Content-Length": "0"})[0] == 200
    status, out, _ = _call(base + "/api/scramble", "POST", {"action": "next"})
    assert status == 200 and out["text"] == SCRAMBLES[1] and out["can_prev"]
    assert _call(base + "/api/scramble", "POST", {"action": "up"})[0] == 400
    status, out, _ = _call(base + "/api/input", "POST", {"action": "press"})
    assert status == 200 and out["phase"] == "holding" and out["events"] == ["attempt", "hold"]
    assert _call(base + "/api/input", "POST", {"action": "escape"})[1]["phase"] == "idle"
    assert _call(base + "/api/input", "POST", {})[0] == 400
    req = urllib.request.Request(base + "/api/input", b"{oops", method="POST")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=5)
    assert err.value.code == 400


def test_cameras(served):
    app, base = served
    assert _call(base + "/api/cameras")[1] == {"cameras": [], "name": None}
    assert _call(base + "/api/settings", "POST", {"view": "below"})[0] == 400


def test_cube_model(served):
    app, base = served
    status, cube, _ = _call(base + "/api/cube")
    assert status == 200 and cube["faces"] == "URFDLB" and len(cube["moves"]["R"]["perm"]) == 54


def _solve_through_http(app, base):
    _run(app, 0.5)
    app.input("press", 0.5)
    _run(app, 1.0)
    app.input("release", 1.0)
    _run(app, 3.0)
    app.input("press", 3.0)
    _run(app, 3.2)
    app.settle()
    return app.snapshot()["last_solve"]


def test_moments_in_doubt_are_marked(served):
    app, base = served
    sid = _solve_through_http(app, base)
    path = app.solve_path(sid)
    record = SolveRecord.load(path)
    at = record.start + 0.5
    record.healed = [TimedMove("R", at, at + 0.2)]
    record.healing = {"status": "unsure", "verification": {"unsure": [[at, at + 0.2]]}}
    record.save(path)
    url = base + f"/api/solves/{sid}"
    moment = _call(url)[1]["doubts"]["moments"][0]
    assert moment == {"start": 0.5, "end": 0.7, "first": 0, "last": 0, "mark": None}
    status, detail, _ = _call(url + "/marks", "POST", {"start": 0.5, "mark": "wrong"})
    assert status == 200 and detail["doubts"]["moments"][0]["mark"] == "wrong"
    assert SolveRecord.load(path).healing["marks"][0]["mark"] == "wrong"
    for bad in (
        {"start": 9, "mark": "right"},
        {"start": 0.5, "mark": "x"},
        {"start": "0.5", "mark": "right"},
        {},
    ):
        assert _call(url + "/marks", "POST", bad)[0] == 400


def test_solves_sessions_penalties_and_videos(served):
    app, base = served
    sid = _solve_through_http(app, base)
    status, out, _ = _call(base + "/api/solves")
    assert status == 200 and [s["id"] for s in out["solves"]] == [sid]
    assert out["stats"]["count"] == 1
    status, detail, _ = _call(base + f"/api/solves/{sid}")
    assert status == 200 and detail["time"] == pytest.approx(2.0)
    assert detail["video"] == f"/video/{sid}.mp4"
    assert _call(base + "/api/solves/solve_20000101_000000")[0] == 404
    status, out, _ = _call(base + "/api/analytics")
    assert status == 200 and [s["id"] for s in out["solves"]] == [sid]
    status, detail, _ = _call(base + f"/api/solves/{sid}", "POST", {"penalty": "+2"})
    assert status == 200 and detail["penalty"] == "+2"
    assert _call(base + f"/api/solves/{sid}", "POST", {"penalty": "+5"})[0] == 400
    assert not detail["can_heal"]  # this app heals nothing
    assert _call(base + f"/api/solves/{sid}/heal", "POST", {"action": "start"})[0] == 400

    # the video, whole and in ranges (the stand-in recorder writes b"video")
    status, body, headers = _call(base + f"/video/{sid}.mp4")
    assert status == 200 and body == b"video" and headers["Accept-Ranges"] == "bytes"
    status, body, headers = _call(base + f"/video/{sid}.mp4", headers={"Range": "bytes=1-3"})
    assert status == 206 and body == b"ide" and headers["Content-Range"] == "bytes 1-3/5"
    status, body, headers = _call(base + f"/video/{sid}.mp4", headers={"Range": "bytes=-2"})
    assert status == 206 and body == b"eo"
    status, _, headers = _call(base + f"/video/{sid}.mp4", headers={"Range": "bytes=9-"})
    assert status == 416 and headers["Content-Range"] == "bytes */5"
    assert _call(base + "/video/settings.json")[0] == 404

    # sessions
    status, out, _ = _call(base + "/api/sessions", "POST", {"name": "OH"})
    assert status == 200 and out["current"] == out["id"]
    new = out["id"]
    assert _call(base + "/api/solves")[1]["solves"] == []
    old = [s for s in out["sessions"] if s["id"] != new][0]["id"]
    assert [s["id"] for s in _call(base + f"/api/solves?session={old}")[1]["solves"]] == [sid]
    status, out, _ = _call(base + f"/api/sessions/{new}", "POST", {"name": "One hand"})
    assert status == 200 and "One hand" in {s["name"] for s in out["sessions"]}
    status, out, _ = _call(base + f"/api/sessions/{old}", "POST", {"current": True})
    assert out["current"] == old
    assert _call(base + "/api/sessions/s99", "POST", {"current": True})[0] == 404
    status, out, _ = _call(base + f"/api/sessions/{new}", "DELETE")
    assert status == 200 and new not in {s["id"] for s in out["sessions"]}

    status, out, _ = _call(base + f"/api/solves/{sid}", "DELETE")
    assert status == 200 and not list(app.folder.glob(f"{sid}.*"))
    assert _call(base + f"/video/{sid}.mp4")[0] == 404


def test_healing_is_started_and_stopped_from_the_solve(make, tmp_path):  # noqa: F811
    web = tmp_path / "web"
    web.mkdir()
    app = make(queue=True)
    app.cube.state = _state(SCRAMBLES[0])
    app.queue.paused = lambda: True  # it stays queued
    server = TimerServer(app, web, port=0).start()
    try:
        base = server.url.rstrip("/")
        sid = _solve_through_http(app, base)
        assert _call(base + "/api/state")[1]["healing"] == []
        status, detail, _ = _call(base + f"/api/solves/{sid}/heal", "POST", {})
        assert status == 200 and detail["status"] == "queued" and detail["healing"]
        assert _call(base + "/api/state")[1]["queue"]["queued"][0]["id"] == sid
        status, detail, _ = _call(base + f"/api/solves/{sid}/heal", "POST", {"action": "stop"})
        assert status == 200 and detail["status"] is None and not detail["healing"]
        assert _call(base + f"/api/solves/{sid}/heal", "POST", {"action": "now"})[0] == 400
        assert _call(base + "/api/solves/solve_20000101_000000/heal", "POST", {})[0] == 404
    finally:
        server.stop()


def test_spoken_alert_clips(make, tmp_path):  # noqa: F811
    from mlcube.web.voice import Voice

    from .test_voice import FakeSwift

    web = tmp_path / "web"
    web.mkdir()
    voice = Voice(tmp_path / "voice", synth=FakeSwift()).start()
    voice.wait(10)
    server = TimerServer(make(), web, port=0, voice=voice).start()
    bare = TimerServer(make(), web, port=0).start()
    try:
        base = server.url.rstrip("/")
        status, info, _ = _call(base + "/api/voice")
        assert status == 200 and info["ready"] and info["clips"]["8"] == "/api/voice/8.wav"
        status, body, headers = _call(base + "/api/voice/8.wav")
        assert status == 200 and body[:4] == b"RIFF" and "wav" in headers["Content-Type"]
        assert _call(base + "/api/voice/15.wav")[0] == 404
        assert _call(base + "/api/voice/..%2Fmanifest.wav")[0] == 404
        base = bare.url.rstrip("/")
        assert _call(base + "/api/voice")[:2] == (200, {"ready": False})
        assert _call(base + "/api/voice/8.wav")[0] == 404
    finally:
        server.stop()
        bare.stop()


def test_server_sent_events(served):
    app, base = served
    with urllib.request.urlopen(base + "/api/events", timeout=5) as r:
        assert r.headers["Content-Type"] == "text/event-stream"
        assert r.readline() == b"event: state\n"
        data = json.loads(r.readline().removeprefix(b"data: "))
        assert data["phase"] == "idle"
        r.readline()
        threading.Thread(target=_solve_through_http, args=(app, base)).start()
        names = set()
        for _ in range(400):
            line = r.readline()
            if line.startswith(b"event: "):
                names.add(line.strip().removeprefix(b"event: ").decode())
            if "solves" in names:
                break
        assert names == {"state", "solves"}


def test_only_real_changes_of_the_healing_progress_make_an_event():
    def snap(fraction, elapsed, left):
        progress = {
            "stage": "healing",
            "step": "healing",
            "stages": ["healing"],
            "fraction": fraction,
            "overall": elapsed / (elapsed + left),
            "text": "pass 1 of 3 · stretch 4 of 40",
            "elapsed": elapsed,
            "left": left,
        }
        queued = [{"id": "b", "position": 1, "wait": left}]
        return {"timer": {}, "live": {}, "queue": {
            "length": 2, "current": "a", "stage": "healing", "paused": False,
            "progress": progress, "queued": queued}}  # fmt: skip

    assert _steady(snap(0.4, 10.0, 50)) == _steady(snap(0.4, 12.5, 47))  # time passing alone
    assert _steady(snap(0.4, 10.0, 50)) != _steady(snap(0.45, 10.0, 50))  # the worker got on
    assert _steady({"timer": {}, "live": {}, "queue": None})["queue"] is None


def test_camera_stream(served):
    app, base = served
    _run(app, 0.1)
    with urllib.request.urlopen(base + "/camera.mjpg", timeout=5) as r:
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        assert r.readline() == b"--frame\r\n"
        assert r.readline() == b"Content-Type: image/jpeg\r\n"
        n = int(r.readline().split(b":")[1])
        r.readline()
        jpeg = r.read(n)
        assert jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"


def _watch(base, query):
    """A camera stream, read up to its first picture."""
    r = urllib.request.urlopen(f"{base}/camera.mjpg?{query}", timeout=5)
    _picture(r)
    return r


def _picture(r):
    assert r.readline() == b"--frame\r\n"
    r.readline()
    n = int(r.readline().split(b":")[1])
    r.readline()
    assert r.read(n + 2)[:2] == b"\xff\xd8"


def test_a_page_has_one_camera_stream(served):
    """Browsers keep streams the page has left (WebKit) and open 6 connections at most."""
    app, base = served
    _run(app, 0.1)
    other, unnamed = _watch(base, "page=b&stream=1"), _watch(base, "")
    mine = [_watch(base, f"page=a&stream={n}") for n in range(8)]
    for r in mine[:-1]:
        assert r.read() == b""  # ended by the server
    _run(app, 0.2)
    for r in (mine[-1], other, unnamed):
        _picture(r)
        r.close()


def test_a_page_ends_its_camera_stream(served):
    app, base = served
    _run(app, 0.1)
    stop = base + "/api/camera/stop"
    old, new = _watch(base, "page=a&stream=1"), _watch(base, "page=a&stream=2")
    assert old.read() == b""
    assert _call(stop, "POST", {"page": "a", "stream": 1})[0] == 200  # late: not the newer one
    _run(app, 0.2)
    _picture(new)
    assert _call(stop, "POST", {"page": "a", "stream": 2})[0] == 200
    new.read()  # comes to an end
    assert _call(stop, "POST", {"page": "a", "stream": 2})[0] == 200  # nothing left to end
    assert _call(stop, "POST", {})[0] == 400


def test_parse_range():
    assert parse_range("bytes=0-99", 1000) == (0, 99)
    assert parse_range("bytes=500-", 1000) == (500, 999)
    assert parse_range("bytes=-100", 1000) == (900, 999)
    assert parse_range("bytes=900-2000", 1000) == (900, 999)
    assert parse_range("bytes=0-1, 5-6", 1000) == (0, 1)
    assert parse_range("bytes=1000-", 1000) is None
    assert parse_range("bytes=5-1", 1000) is None
    with pytest.raises(ValueError):
        parse_range("items=0-1", 1000)


def test_solves_are_imported_and_their_videos_kept(served, tmp_path):
    app, base = served
    other = tmp_path / "other"
    path = SolveHistory(other).add(SolveRecord(moves=[], time=9.5))
    path.with_suffix(".mp4").write_bytes(b"film" * 500)
    app.set_settings({"video_gb": 1e-6})
    status, got, _ = _call(base + "/api/import", "POST", {"folder": str(other)})
    assert status == 200 and got["added"] == 1 and got["kept_all"]
    assert app.get_settings()["video_gb"] == 0
    assert [s["id"] for s in app.solves("legacy")["solves"]] == [path.stem]
    status, got, _ = _call(base + "/api/import", "POST", {"folder": str(tmp_path / "none")})
    assert status == 400 and "not a folder" in got["error"]


def test_storage_says_where_the_solves_are_and_their_size(served, tmp_path):
    app, base = served
    app.folder = tmp_path / "solves here"
    folder = str(app.folder.resolve())
    url = base + "/api/storage"
    assert _call(url)[1] == {"folder": folder, "bytes": 0, "video_bytes": 0}  # not there yet
    app.folder.mkdir()
    (app.folder / "a.json").write_bytes(b"x" * 10)
    assert _call(url)[1] == {"folder": folder, "bytes": 10, "video_bytes": 0}
    (app.folder / "a.mp4").write_bytes(b"x" * 500)
    (app.folder / "gone.mp4").symlink_to(app.folder / "nothing")  # as a file deleted meanwhile
    assert _call(url)[1] == {"folder": folder, "bytes": 510, "video_bytes": 500}


def test_the_solves_folder_is_opened_and_no_other(served, tmp_path, monkeypatch):
    app, base = served
    app.folder = tmp_path / "solves here"
    ran, code = [], 0

    def run(args, **_):
        ran.append(args)
        return subprocess.CompletedProcess(args, code, "", "no Finder" if code else "")

    monkeypatch.setattr("mlcube.web.controller.subprocess.run", run)
    url = base + "/api/storage/open"
    assert _call(url, "POST", {}, {"Origin": "https://evil.example"})[0] == 403
    assert not ran
    assert _call(url, "POST", {"folder": "/"})[0] == 200
    assert ran == [["/usr/bin/open", str(app.folder.resolve())]] and app.folder.is_dir()
    code = 1
    status, got, _ = _call(url, "POST")
    assert status == 500 and "no Finder" in got["error"]
