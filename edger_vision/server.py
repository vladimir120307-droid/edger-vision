"""The operator's screen: a page in the browser of the vision PC."""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from . import view
from .optimise import Machine
from .station import Outcome, Station, checked

log = logging.getLogger(__name__)
UI = Path(__file__).parent / "ui"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2"}


class Screen:
    def __init__(self, station: Station, port: int = 8765, simulated: bool = False, host: str = "127.0.0.1"):
        self.station, self.simulated = station, simulated
        self.news = threading.Condition()
        self.version = 0
        self.recent: deque[tuple[int, dict, bytes | None]] = deque(maxlen=20)
        self.link = True
        self.running, self.single = True, 0
        station.done = self.show
        screen = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                screen._get(self)

            def do_POST(self):
                screen._post(self)

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer((host, port), Handler)
        self.http.daemon_threads = True
        self.url = f"http://{host}:{self.http.server_address[1]}/"
        threading.Thread(target=self.http.serve_forever, daemon=True, name="screen").start()

    # From the station

    def show(self, o: Outcome) -> None:
        with self.station.lock:
            products, machine = list(self.station.products), self.station.machine
        data, picture = view.outcome_data(o, products, machine), None
        if o.picture is not None:
            ok, jpg = cv2.imencode(".jpg", o.picture, [cv2.IMWRITE_JPEG_QUALITY, 82])
            picture = jpg.tobytes() if ok else None
        with self.news:
            self.version += 1
            self.recent.append((self.version, data, picture))
            self.news.notify_all()

    def linked(self, on: bool) -> None:
        with self.news:
            self.link = on
            self.version += 1
            self.news.notify_all()

    def wait_until_running(self) -> None:
        with self.news:
            self.news.wait_for(lambda: self.running or self.single)
            self.single = max(self.single - 1, 0)

    # From the page

    def state(self) -> dict:
        s = self.station
        with s.lock:
            products = [view.product_data(p) for p in s.products]
            machine = view.machine_data(s.machine)
        last = self.recent[-1] if self.recent else None
        return {
            "version": self.version,
            "link": self.link,
            "running": self.running,
            "simulated": self.simulated,
            "products": products,
            "machine": machine,
            "picture": f"api/picture/{last[0]}" if last and last[2] else None,
            "result": last[1] if last else None,
        }

    def _get(self, h: BaseHTTPRequestHandler) -> None:
        path, _, query = h.path.partition("?")
        if path == "/api/state":
            since = query.removeprefix("since=")
            with self.news:
                self.news.wait_for(lambda: str(self.version) != since, 20)
                self._json(h, self.state())
        elif path.startswith("/api/picture/"):
            for version, _, picture in self.recent:
                if picture and path == f"/api/picture/{version}":
                    return self._send(h, 200, "image/jpeg", picture)
            self._send(h, 404, "text/plain", b"gone")
        else:
            file = (UI / (path.lstrip("/") or "index.html")).resolve()
            if file.is_file() and file.is_relative_to(UI) and file.suffix in TYPES:
                self._send(h, 200, TYPES[file.suffix], file.read_bytes())
            else:
                self._send(h, 404, "text/plain", b"not found")

    def _post(self, h: BaseHTTPRequestHandler) -> None:
        # Only this page may change the machine, not another site open in the same browser.
        if h.headers.get("Content-Type") != "application/json" or h.headers.get("Origin") not in (None, self.url[:-1]):
            return self._send(h, 403, "text/plain", b"not from here")
        try:
            body = json.loads(h.rfile.read(int(h.headers["Content-Length"])))
            if h.path == "/api/settings":
                self._json(h, self._settings(body))
            elif h.path == "/api/line":
                with self.news:
                    self.running = bool(body.get("running", self.running))
                    self.single += bool(body.get("next"))
                    self.news.notify_all()
                self._json(h, {"running": self.running})
            else:
                self._send(h, 404, "text/plain", b"not found")
        except (ValueError, TypeError, KeyError) as e:
            self._send(h, 400, "text/plain", str(e).encode())

    def _settings(self, body: dict) -> dict | None:
        products = view.products_from(body["products"])
        with self.station.lock:
            self.station.machine = checked(Machine(**{**vars(self.station.machine), **body["machine"]}))
            self.station.products = products
        last = self.recent[-1][1] if self.recent else None
        return view.replan(last["board"], body["products"], body["machine"]) if last and last["board"] else None

    def _json(self, h, data) -> None:
        self._send(h, 200, "application/json", json.dumps(data).encode())

    @staticmethod
    def _send(h, status: int, kind: str, body: bytes) -> None:
        h.send_response(status)
        h.send_header("Content-Type", kind)
        h.send_header("Content-Length", str(len(body)))
        h.send_header("Cache-Control", "no-store")
        h.end_headers()
        h.wfile.write(body)

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()
