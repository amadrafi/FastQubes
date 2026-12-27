"""The timer app's local web server: the page, the JSON API, server-sent events, the camera as
MJPEG, the solves' videos with HTTP ranges and the spoken alerts' clips. Standard library only
(``http.server``); it listens on 127.0.0.1 alone. Routes and shapes are
``docs/design/timer-app.md``'s.

    server = TimerServer(app, Path("web"), port=8765)
    server.start()                 # serves on threads of its own
    ...
    server.stop()

Errors answer ``{"error": text}``: 400 for a bad request (``ValueError``), 403 for a request
another site made (``Forbidden``), 404 for something that is not there (``KeyError``), 413 for a
body over ``MAX_BODY``, 500 for anything else.

127.0.0.1 keeps other machines out, not other web sites: a page open in the same browser can send
requests here, or point a name of its own at 127.0.0.1 (DNS rebinding) and read the answers, the
camera's picture among them. So ``Handler._guard`` takes only requests for this server's own names
(``Host``) that this page, or no page, made (``Origin``, ``Sec-Fetch-Site``).
"""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import socket
import sys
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
MAX_BODY = 64 << 10  # bytes of a request's JSON: the page sends a few hundred at most
# Sent with every answer: only this server's files run in the page, no other site may frame it or
# load the camera, the videos or the API from it.
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; object-src 'none'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}
# Snapshot fields that change all the time; a change in them alone is no reason for an event
# (the page runs its own clock between snapshots).
VOLATILE = {"timer": ("elapsed", "inspection"), "live": ("fps", "ms", "tps")}
# The same in the healing queue: times, and the share of the solve done, which is reckoned from
# them. The stage's own fraction and text come from the worker a few times a second at most.
QUEUE_VOLATILE = {"progress": ("elapsed", "left", "overall"), "queued": ("wait",)}
PLACEHOLDER = b"""<!doctype html><meta charset="utf-8"><title>Cube timer</title>
<p>The page is not built yet: npm install and npm run build in web/.
The API is at <a href="/api/state">/api/state</a>.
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


class Forbidden(Exception):
    """A request another web site made."""


class TooLarge(Exception):
    """A request body over ``MAX_BODY``."""


class Handler(BaseHTTPRequestHandler):
    server_version = "MLCubeTimer/1"
    sys_version = ""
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

    def end_headers(self) -> None:
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        super().end_headers()

    # ---------------------------------------------------------------- routing
    def _guard(self, method: str, path: str) -> None:
        """``Forbidden`` unless the request is for this server's own name and came from its own
        page or from no page (typed in, a script). Following a link here is fine: the page alone."""
        port = self.server.server_address[1]
        own = {f"{name}:{port}" for name in ("127.0.0.1", "localhost")}
        if (self.headers.get("Host") or "").lower() not in own:
            raise Forbidden("not this server's address")
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in {f"http://{name}" for name in own}:
            raise Forbidden("asked for by another site")
        opened = method in ("GET", "HEAD") and path in ("/", "/index.html")
        site = self.headers.get("Sec-Fetch-Site", "none")  # browsers send it, pages cannot
        if site not in ("same-origin", "none") and not opened:
            raise Forbidden("asked for by another site")

    def _route(self, method: str) -> None:
        url = urlparse(self.path)
        path, query = unquote(url.path), parse_qs(url.query)
        try:
            self._guard(method, path)
            if method in ("GET", "HEAD"):
                self._get(path, query, head=method == "HEAD")
            elif method == "POST":
                self._post(path, self._body())
            elif method == "DELETE":
                self._delete(path)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Forbidden as err:
            self.close_connection = True  # its body is not read
            self._json({"error": str(err)}, 403)
        except TooLarge as err:
            self.close_connection = True
            self._json({"error": str(err)}, 413)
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
            self._camera((query.get("page") or [""])[0], (query.get("stream") or [""])[0])
        elif path == "/api/settings":
            self._json(app.get_settings())
        elif path == "/api/cameras":
            self._json(app.cameras())
        elif path == "/api/storage":
            self._json(app.storage())
        elif path == "/api/sessions":
            self._json(app.list_sessions())
        elif path == "/api/solves":
            self._json(app.solves((query.get("session") or [None])[0]))
        elif m := re.fullmatch(r"/api/solves/([\w.-]+)", path):
            self._json(app.solve_detail(m[1]))
        elif path == "/api/analytics":
            self._json(app.analytics((query.get("session") or [None])[0]))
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
        elif path == "/api/camera/stop":
            self.server.streams.stop(str(_field(body, "page")), str(_field(body, "stream")))
            self._json({"ok": True})
        elif path == "/api/scramble":
            self._json(app.scramble(_field(body, "action")))
        elif path == "/api/settings":
            self._json(app.set_settings(body))
        elif path == "/api/sessions":
            sid = app.create_session(_field(body, "name"))
            self._json({"id": sid, **app.list_sessions()})
        elif path == "/api/storage/open":  # takes no path: only ever the solves' folder
            app.open_folder()
            self._json({"ok": True})
        elif path == "/api/import":
            self._json(app.import_solves(_field(body, "folder")))
        elif m := re.fullmatch(r"/api/sessions/([\w.-]+)", path):
            app.change_session(m[1], body)
            self._json(app.list_sessions())
        elif m := re.fullmatch(r"/api/solves/([\w.-]+)/heal", path):
            app.heal(m[1], body.get("action", "start"))
            self._json(app.solve_detail(m[1]))
        elif m := re.fullmatch(r"/api/solves/([\w.-]+)/marks", path):
            start = _field(body, "start")
            if isinstance(start, bool) or not isinstance(start, (int, float)):
                raise ValueError("start must be a number")
            app.mark(m[1], start, _field(body, "mark"))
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
        length = (self.headers.get("Content-Length") or "0").strip()
        if not re.fullmatch(r"[0-9]{1,18}", length):
            self.close_connection = True  # where the body ends is not known
            raise ValueError(f"bad Content-Length {length!r}")
        n = int(length)
        if n > MAX_BODY:
            raise TooLarge(f"the body is over {MAX_BODY} bytes")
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

    def _camera(self, page: str, stream: str) -> None:
        """MJPEG of the newest frames, encoded only while someone watches. A page that names
        itself has one stream at a time (``Streams``)."""
        ended = self.server.streams.open(page, stream, self.connection)
        try:
            self._send_camera(ended)
        finally:
            self.server.streams.close(page, ended)

    def _send_camera(self, ended: threading.Event) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        stop, shown, period = self.server.stopping, None, 1 / CAMERA_RATE
        next_at = time.monotonic()
        while not stop.is_set() and not ended.is_set():
            got = self.app.jpeg(PICTURE_WIDTH)
            if got is not None and got[0] != shown:
                shown, data = got
                head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n"
                self.wfile.write(head.encode() + data + b"\r\n")
                self.wfile.flush()
            next_at = max(next_at + period, time.monotonic())
            ended.wait(max(next_at - time.monotonic(), 0.0))


class Streams:
    """The camera streams of the pages open now, one per page: a new one ends the page's last.

    The page cannot be trusted to end them: WebKit goes on receiving the stream of an image that
    was removed. A browser opens 6 connections to a server; with all of them streaming, the
    page's other requests (keys, solves) wait for ever."""

    def __init__(self):
        self._lock = threading.Lock()
        self._open: dict[str, tuple[str, threading.Event, socket.socket]] = {}

    def open(self, page: str, stream: str, connection: socket.socket) -> threading.Event:
        """Set when the stream is to end. No ``page``: nothing but its reader ends it."""
        ended = threading.Event()
        if page:
            with self._lock:
                self._end(page)
                self._open[page] = (stream, ended, connection)
        return ended

    def stop(self, page: str, stream: str) -> None:
        """Ends a page's stream, unless the page has a newer one already."""
        with self._lock:
            if page in self._open and self._open[page][0] == stream:
                self._end(page)

    def close(self, page: str, ended: threading.Event) -> None:
        """The stream is over: forget it, but not one that took its place."""
        with self._lock:
            if page in self._open and self._open[page][1] is ended:
                del self._open[page]

    def _end(self, page: str) -> None:
        if (got := self._open.pop(page, None)) is None:
            return
        _, ended, connection = got
        ended.set()
        try:
            connection.shutdown(socket.SHUT_RDWR)  # also when a write waits for its reader
        except OSError:  # closed already
            pass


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


class _Http(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        """A page that closed its connection is nothing to report."""
        if not isinstance(sys.exception(), ConnectionError):
            log.exception("a request from %s", client_address)


class TimerServer:
    """``app`` (a ``TimerApp``) served from 127.0.0.1:``port``, the page from ``web``, the
    spoken alerts from ``voice`` (``mlcube.web.voice.Voice``; ``None``: the page speaks them
    itself). A thread calls ``app.poll()`` a few times a second."""

    def __init__(self, app, web: str | Path, port: int = 8765, host: str = "127.0.0.1", voice=None):
        self.httpd = _Http((host, port), Handler)
        self.httpd.app, self.httpd.web = app, Path(web)
        self.httpd.stopping = threading.Event()
        self.httpd.streams = Streams()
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
