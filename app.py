"""Optical Darkroom & Metrology Bench GUI server for Eigenfaces + 2-Layer Neural Net."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from core.ml_engine import LabEngine

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"

ENGINE: LabEngine | None = None
BOOTSTRAP_CACHE: bytes | None = None
ENGINE_LOCK = threading.Lock()


def get_engine() -> LabEngine:
    global ENGINE
    if ENGINE is None:
        with ENGINE_LOCK:
            if ENGINE is None:
                ENGINE = LabEngine()
    return ENGINE


def get_bootstrap_bytes() -> bytes:
    global BOOTSTRAP_CACHE
    if BOOTSTRAP_CACHE is None:
        eng = get_engine()
        payload = eng.get_bootstrap()
        BOOTSTRAP_CACHE = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return BOOTSTRAP_CACHE


class DarkroomHandler(BaseHTTPRequestHandler):
    """Serves static frontend assets and JSON ML endpoints."""

    server_version = "EigenfacesDarkroom/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-asset access logs while keeping errors visible
        pass

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        raw = data if isinstance(data, (bytes, bytearray)) else json.dumps(data, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/bootstrap":
            try:
                self._send_json(get_bootstrap_bytes())
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/reconstruct":
            try:
                qs = parse_qs(parsed.query)
                split = qs.get("split", ["val"])[0]
                idx = int(qs.get("idx", ["0"])[0])
                k = int(qs.get("k", ["50"])[0])
                res = get_engine().reconstruct(split=split, idx=idx, k=k)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/grad-check":
            try:
                res = get_engine().run_grad_check()
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        # Serve static files from web/
        rel_path = "index.html" if path == "/" else path.lstrip("/")
        target = (WEB_DIR / rel_path).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Resource not found")
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"

        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            if path == "/api/train":
                res = get_engine().run_training(body)
                self._send_json(res)
            elif path == "/api/experiments/optimizers":
                res = get_engine().run_optimizer_experiment(body)
                self._send_json(res)
            elif path == "/api/experiments/dropout":
                res = get_engine().run_dropout_experiment(body)
                self._send_json(res)
            else:
                self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Eigenfaces Optical Darkroom GUI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    print("Initializing Olivetti Faces & PCAFromScratch (SVD)...")
    get_bootstrap_bytes()
    server = ThreadingHTTPServer((args.host, args.port), DarkroomHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Optical Darkroom Bench ready at {url}")

    if not args.no_browser and os.environ.get("DISPLAY"):
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Optical Darkroom Bench.")
        server.server_close()


if __name__ == "__main__":
    main()
