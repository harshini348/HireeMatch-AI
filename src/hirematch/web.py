"""Minimal local web interface built with Python's standard library http.server.

Zero external web framework dependencies required; keeps the portfolio repo fast,
lightweight, and easy to inspect.
"""

from __future__ import annotations

import base64
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from hirematch.config import SAMPLES_DIR, STATIC_DIR
from hirematch.io_utils import read_document_text, read_uploaded_bytes
from hirematch.pipeline import HireMatchPipeline


def _load_sample_payload() -> dict[str, str]:
    resume_path = SAMPLES_DIR / "resume_ml_student.txt"
    jd_path = SAMPLES_DIR / "jd_ml_intern.txt"
    return {
        "resume_text": read_document_text(resume_path) if resume_path.exists() else "",
        "jd_text": read_document_text(jd_path) if jd_path.exists() else "",
    }


def make_handler(pipeline: HireMatchPipeline) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to a loaded HireMatchPipeline."""
    index_path: Path = STATIC_DIR / "index.html"

    class HireMatchHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server logs concise and clean.
            print(f"[HireMatch Web] {self.address_string()} - {format % args}")

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/", "/index.html"}:
                if not index_path.exists():
                    self._send_json({"error": "UI template not found."}, HTTPStatus.NOT_FOUND)
                    return
                self._send_html(index_path.read_text(encoding="utf-8"))
                return

            if self.path == "/api/health":
                self._send_json({"status": "ok", "model": pipeline.matcher.name})
                return

            if self.path == "/api/sample":
                self._send_json(_load_sample_payload())
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"error": "Invalid Content-Length header."}, HTTPStatus.BAD_REQUEST)
                return

            if content_length > 8 * 1024 * 1024:
                self._send_json({"error": "Payload too large (max 8 MB)."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return

            raw_body = self.rfile.read(content_length)
            try:
                data = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"error": "Request body must be valid JSON."}, HTTPStatus.BAD_REQUEST)
                return

            if self.path == "/api/parse-upload":
                filename = str(data.get("filename", "upload.txt"))
                encoded = str(data.get("content_base64", ""))
                try:
                    raw_bytes = base64.b64decode(encoded, validate=True)
                    text = read_uploaded_bytes(filename, raw_bytes)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"filename": filename, "text": text})
                return

            if self.path == "/api/match":
                resume_text = str(data.get("resume_text", "")).strip()
                jd_text = str(data.get("jd_text", "")).strip()
                if not resume_text or not jd_text:
                    self._send_json(
                        {"error": "Please provide both resume text and job description text."},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                result = pipeline.match(resume_text, jd_text)
                self._send_json(result.to_dict())
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return HireMatchHandler


def serve(host: str = "127.0.0.1", port: int = 8000, pipeline: HireMatchPipeline | None = None) -> None:
    """Start the local HireMatch AI web server."""
    active_pipeline = pipeline or HireMatchPipeline()
    handler = make_handler(active_pipeline)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"HireMatch AI web UI running at http://{host}:{port}  (Ctrl+C to stop)")
    print(f"Active model: {active_pipeline.matcher.name}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()
