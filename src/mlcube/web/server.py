"""The timer app's local web server: the page, the JSON API, server-sent events, the camera as
MJPEG, the solves' videos with HTTP ranges and the spoken alerts' clips. Standard library only
(``http.server``); it listens on 127.0.0.1 alone. Routes and shapes are
``docs/design/timer-app.md``'s.

    server = TimerServer(app, Path("web"), port=8765)
    server.start()                 # serves on threads of its own
    ...
    server.stop()

Errors answer ``{"error": text}``: 400 for a bad request (``ValueError``), 404 for something
that is not there (``KeyError``), 500 for anything else.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from mlcube.web.controller import PICTURE_WIDTH, cube_model

log = logging.getLogger(__name__)

STATE_RATE = 30.0  # state events a second at most
STATE_EVERY = 2.0  # seconds: a state event at least this often
CAMERA_RATE = 30.0  # MJPEG frames a second
CHUNK = 1 << 20  # bytes per write when sending a file
# Snapshot fields that change all the time; a change in them alone is no reason for an event
# (the page runs its own clock between snapshots).
VOLATILE = {"timer": ("elapsed", "inspection"), "live": ("fps", "ms", "tps")}
# The same in the healing queue: times, and the share of the solve done, which is reckoned from
# them. The stage's own fraction and text come from the worker a few times a second at most.
QUEUE_VOLATILE = {"progress": ("elapsed", "left", "overall"), "queued": ("wait",)}
PLACEHOLDER = b"""<!doctype html><meta charset="utf-8"><title>Cube timer</title>
<p>The page (web/index.html) is not there yet. The API is at <a href="/api/state">/api/state</a>.
"""


def _steady(snapshot: dict) -> dict:
    out = dict(snapshot)
    for key, fields in VOLATILE.items():
        out[key] = {k: v for k, v in snapshot.get(key, {}).items() if k not in fields}
    queue = snapshot.get("queue")
    if isinstance(queue, dict):
        out["queue"] = steady = dict(queue)
        if isinstance(queue.get("progress"), dict):
            drop = QUEUE_VOLATILE["progress"]
            steady["progress"] = {k: v for k, v in queue["progress"].items() if k not in drop}
        if isinstance(queue.get("queued"), list):
            drop = QUEUE_VOLATILE["queued"]
            steady["queued"] = [
                {k: v for k, v in q.items() if k not in drop} for q in queue["queued"]
            ]
    return out


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    """(first, last) byte of a ``Range: bytes=...`` header (the first range if several); None if
    it cannot be satisfied. ValueError if it is not a byte range at all."""
    m = re.fullmatch(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*(?:,.*)?", header)
    if not m or (m[1] == "" and m[2] == ""):
        raise ValueError(f"bad range {header!r}")
    if m[1] == "":  # the last n bytes
        n = int(m[2])
        return (max(size - n, 0), size - 1) if n > 0 and size > 0 else None
    first = int(m[1])
    last = min(int(m[2]), size - 1) if m[2] else size - 1
    return (first, last) if first <= last and first < size else None


class Handler(BaseHTTPRequestHandler):
    server_version = "MLCubeTimer/1"
    protocol_version = "HTTP/1.1"

    @property
    def app(self):
        return self.server.app

    # ---------------------------------------------------------------- methods
    def do_GET(self) -> None:  # noqa: N802 (http.server's names)
        self._route("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._route("HEAD")

    def do_POST(self) -> None:  # noqa: N802
        self._route("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._route("DELETE")

    def log_message(self, fmt: str, *args) -> None:
        log.debug("%s %s", self.address_string(), fmt % args)

    # ---------------------------------------------------------------- routing
    def _route(self, method: str) -> None:
        url = urlparse(self.path)
        path, query = unquote(url.path), parse_qs(url.query)
        try:
            if method in ("GET", "HEAD"):
                self._get(path, query, head=method == "HEAD")
            elif method == "POST":
                self._post(path, self._body())
            elif method == "DELETE":
                self._delete(path)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except KeyError as err:
            self._json({"error": f"not found: {err.args[0] if err.args else path}"}, 404)
        except ValueError as err:
            self._json({"error": str(err)}, 400)
        except Exception as err:  # noqa: BLE001
            log.exception("%s %s", method, path)
            self._json({"error": f"{type(err).__name__}: {err}"}, 500)

    def _get(self, path: str, query: dict, head: bool = False) -> None:
        app = self.app
        if path in ("/", "/index.html"):
            self._file(self.server.web / "index.html", head, fallback=PLACEHOLDER)
        elif path.startswith("/static/"):
            self._static(path.removeprefix("/static/"), head)
        elif path == "/api/state":
            self._json(app.snapshot())
        elif path == "/api/events":
            self._events()
        elif path == "/camera.mjpg":
            self._camera()
        elif path == "/api/settings":
            self._json(app.get_settings())
        elif path == "/api/sessions":
            self._json(app.list_sessions())
        elif path == "/api/solves":
            self._json(app.solves((query.get("session") or [None])[0]))
        elif m := re.fullmatch(r"/api/solves/([\w.-]+)", path):
            self._json(app.solve_detail(m[1]))
        elif path == "/api/cube":
            self._json(self.server.cube)
        elif path == "/api/voice":
            voice = self.server.voice
            self._json(voice.info() if voice else {"ready": False})
        elif m := re.fullmatch(r"/api/voice/(\w+)\.wav", path):
            if self.server.voice is None:
                raise KeyError(path)
            self._file(self.server.voice.path(m[1]), head)
        elif m := re.fullmatch(r"/video/([\w.-]+)", path):
            self._video(app.video_path(m[1]), head)
        else:
            raise KeyError(path)

    def _post(self, path: str, body: dict) -> None:
        app = self.app
        if path == "/api/input":
            self._json({"events": app.input(_field(body, "action")), **_phase(app)})
        elif path == "/api/scramble":
            self._json(app.scramble(_field(body, "action")))
        elif path == "/api/settings":
            self._json(app.set_settings(body))
        elif path == "/api/sessions":
            sid = app.create_session(_field(body, "name"))
            self._json({"id": sid, **app.list_sessions()})
        elif m := re.fullmatch(r"/api/sessions/([\w.-]+)", path):
            app.change_session(m[1], body)
            self._json(app.list_sessions())
        elif m := re.fullmatch(r"/api/solves/([\w.-]+)/heal", path):
            app.heal(m[1], body.get("action", "start"))
            self._json(app.solve_detail(m[1]))
        elif m := re.fullmatch(r"/api/solves/([\w.-]+)", path):
            app.set_penalty(m[1], _field(body, "penalty"))
            self._json(app.solve_detail(m[1]))
        else:
            raise KeyError(path)

    def _delete(self, path: str) -> None:
        app = self.app
        if m := re.fullmatch(r"/api/sessions/([\w.-]+)", path):
            app.delete_session(m[1])
            self._json(app.list_sessions())
        elif m := re.fullmatch(r"/api/solves/([\w.-]+)", path):
            app.delete_solve(m[1])
            self._json({"deleted": m[1]})
        else:
            raise KeyError(path)

    # ---------------------------------------------------------------- answers
    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if not raw.strip():
            return {}
        try:
            body = json.loads(raw)
        except json.JSONDecodeError as err:
            raise ValueError(f"the body is not JSON: {err}") from err
        if not isinstance(body, dict):
            raise ValueError("the body must be a JSON object")
        return body

    def _json(self, obj, status: int = 200) -> None:
        data = json.dumps(obj, allow_nan=False, default=_plain).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _static(self, rel: str, head: bool) -> None:
        web = self.server.web.resolve()
        path = (web / rel).resolve()
        if web not in path.parents or not path.is_file():
            raise KeyError(rel)
        self._file(path, head)

    def _file(self, path: Path, head: bool, fallback: bytes | None = None) -> None:
        if not path.is_file():
            if fallback is None:
                raise KeyError(path.name)
            data, kind = fallback, "text/html; charset=utf-8"
        else:
            data = path.read_bytes()
            kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if kind.startswith("text/") or kind in ("application/json", "application/javascript"):
                kind += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def _video(self, path: Path, head: bool) -> None:
        """The file, or the byte range asked for (206): browsers seek with ranges."""
        size = path.stat().st_size
        first, last, status = 0, size - 1, 200
        if header := self.headers.get("Range"):
            span = parse_range(header, size)
            if span is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            (first, last), status = span, 206
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(last - first + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        if head:
            return
        with path.open("rb") as f:
            f.seek(first)
            left = last - first + 1
            while left > 0 and (chunk := f.read(min(CHUNK, left))):
                self.wfile.write(chunk)
                left -= len(chunk)

    def _events(self) -> None:
        """Server-sent events: ``state`` on a change (at most ``STATE_RATE`` a second, at least
        every ``STATE_EVERY`` s) and ``solves`` when the list or a solve changed."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        app, stop = self.app, self.server.stopping
        last, sent, version = None, 0.0, app.solves_version
        while not stop.is_set():
            snap = app.snapshot()
            steady, now = _steady(snap), time.monotonic()
            if steady != last or now - sent >= STATE_EVERY:
                self._event("state", snap)
                last, sent = steady, now
            if app.solves_version != version:
                version = app.solves_version
                self._event("solves", {"session": snap["session"]})
            stop.wait(1 / STATE_RATE)

    def _event(self, name: str, data) -> None:
        payload = json.dumps(data, allow_nan=False, default=_plain)
        self.wfile.write(f"event: {name}\ndata: {payload}\n\n".encode())
        self.wfile.flush()

    def _camera(self) -> None:
        """MJPEG of the newest frames, encoded only while someone watches."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        stop, shown, period = self.server.stopping, None, 1 / CAMERA_RATE
        next_at = time.monotonic()
        while not stop.is_set():
            got = self.app.jpeg(PICTURE_WIDTH)
            if got is not None and got[0] != shown:
                shown, data = got
                head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n"
                self.wfile.write(head.encode() + data + b"\r\n")
                self.wfile.flush()
            next_at = max(next_at + period, time.monotonic())
            stop.wait(max(next_at - time.monotonic(), 0.0))


def _field(body: dict, key: str):
    if key not in body:
        raise ValueError(f"the body needs {key!r}")
    return body[key]


def _phase(app) -> dict:
    snap = app.snapshot()
    return {"phase": snap["phase"], "timer": snap["timer"]}


def _plain(value):
    """JSON for numpy numbers and anything else with a plain value."""
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON")


class TimerServer:
    """``app`` (a ``TimerApp``) served from 127.0.0.1:``port``, the page from ``web``, the
    spoken alerts from ``voice`` (``mlcube.web.voice.Voice``; ``None``: the page speaks them
    itself). A thread calls ``app.poll()`` a few times a second."""

    def __init__(self, app, web: str | Path, port: int = 8765, host: str = "127.0.0.1", voice=None):
        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.httpd.app, self.httpd.web = app, Path(web)
        self.httpd.stopping = threading.Event()
        self.httpd.cube = cube_model()
        self.httpd.voice = voice
        self.app = app
        self._threads = [
            threading.Thread(target=self.httpd.serve_forever, daemon=True, name="http"),
            threading.Thread(target=self._heartbeat, daemon=True, name="poll"),
        ]

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/"

    def start(self) -> TimerServer:
        for t in self._threads:
            t.start()
        return self

    def _heartbeat(self) -> None:
        while not self.httpd.stopping.wait(0.25):
            try:
                self.app.poll()
            except Exception:  # noqa: BLE001
                log.exception("poll")

    def stop(self) -> None:
        self.httpd.stopping.set()
        self.httpd.shutdown()
        self.httpd.server_close()
