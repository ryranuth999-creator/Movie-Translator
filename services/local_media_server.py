from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
import secrets
from threading import Lock, Thread


_CHUNK_SIZE = 256 * 1024
_MAX_REGISTERED_FILES = 64
_MIME_OVERRIDES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}


def parse_byte_range(header: str | None, file_size: int) -> tuple[int, int] | None:
    """Parse a single HTTP byte Range header into inclusive (start, end) offsets.

    Returns None when no Range header is present. Raises ValueError for unsatisfiable ranges.
    """
    if not header:
        return None
    spec = header.strip()
    if not spec.lower().startswith("bytes="):
        return None
    first_range = spec[6:].split(",", 1)[0].strip()
    if "-" not in first_range or file_size <= 0:
        raise ValueError("Unsatisfiable range")
    start_str, end_str = first_range.split("-", 1)
    if start_str == "":
        suffix_len = int(end_str)
        if suffix_len <= 0:
            raise ValueError("Unsatisfiable suffix range")
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_str)
        end = file_size - 1 if end_str == "" else min(int(end_str), file_size - 1)
        if start < 0 or start >= file_size or end < start:
            raise ValueError("Range out of bounds")
    return start, end


class _RangeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class LocalMediaServer:
    """Lightweight localhost-only HTTP Range server for streaming large (>200 MB) local videos."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._secret = secrets.token_hex(16)
        self._lock = Lock()
        self._files: OrderedDict[str, Path] = OrderedDict()
        owner = self

        class _MediaHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_OPTIONS(self) -> None:
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Range, Content-Type")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_HEAD(self) -> None:
                self._serve(send_body=False)

            def do_GET(self) -> None:
                self._serve(send_body=True)

            def _serve(self, *, send_body: bool) -> None:
                raw_path = self.path.split("?", 1)[0]
                if not raw_path.startswith("/media/"):
                    self._send_empty(404)
                    return
                key = raw_path[len("/media/"):]
                file_path = owner._lookup(key)
                if file_path is None or not file_path.is_file():
                    self._send_empty(404)
                    return
                try:
                    file_size = file_path.stat().st_size
                except OSError:
                    self._send_empty(404)
                    return

                content_type = _MIME_OVERRIDES.get(
                    file_path.suffix.lower(),
                    mimetypes.guess_type(file_path.name)[0] or "application/octet-stream",
                )
                range_header = self.headers.get("Range")
                try:
                    byte_range = parse_byte_range(range_header, file_size)
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if byte_range is not None:
                    start, end = byte_range
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                else:
                    start, end = 0, max(0, file_size - 1)
                    length = file_size
                    self.send_response(200)

                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "private, max-age=3600")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()

                if not send_body or length == 0:
                    return

                try:
                    with file_path.open("rb") as handle:
                        handle.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = handle.read(min(_CHUNK_SIZE, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass

            def _send_empty(self, status: int) -> None:
                self.send_response(status)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", "0")
                self.end_headers()

        self._server = _RangeHTTPServer((host, port), _MediaHandler)
        self.port: int = int(self._server.server_address[1])
        self._thread = Thread(target=self._server.serve_forever, name="local-media-server", daemon=True)
        self._thread.start()

    def register(self, path: Path) -> str:
        resolved = path.resolve()
        stat = resolved.stat()
        suffix = resolved.suffix.lower() or ".mp4"
        digest = sha256(
            f"{self._secret}|{resolved}|{stat.st_mtime_ns}|{stat.st_size}".encode("utf-8")
        ).hexdigest()[:24]
        key = f"{digest}{suffix}"
        with self._lock:
            self._files[key] = resolved
            self._files.move_to_end(key)
            while len(self._files) > _MAX_REGISTERED_FILES:
                self._files.popitem(last=False)
        return f"http://localhost:{self.port}/media/{key}"

    def _lookup(self, key: str) -> Path | None:
        with self._lock:
            return self._files.get(key)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
