"""Serveur HTTP d'ingestion : reçoit un NZB et le remet au même point
d'injection que le watch folder (callback `on_nzb`), via un thread daemon stdlib.

Écoute réservée à 127.0.0.1. Un jeton est obligatoire pour les dépôts.
"""

from __future__ import annotations

import json
import hmac
import io
from xml.etree import ElementTree as ET
import logging
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from src import __version__

logger = logging.getLogger(__name__)

OnNzb = Callable[[Path], None]

_MAX_NZB_BYTES = 64 * 1024 * 1024  # garde-fou : 64 MiB
_DEDUP_MAX = 4096                  # borne mémoire du cache de dédup
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def valid_token(token) -> bool:
    return isinstance(token, str) and re.fullmatch(r"[!-~]{1,512}", token) is not None


def _is_nzb(body: bytes) -> bool:
    # Parse incrementally without keeping the article list. External DTDs are not loaded.
    if b"\0" in body or b"<!ENTITY" in body:
        return False
    try:
        root = None
        for event, elem in ET.iterparse(io.BytesIO(body), events=("start", "end")):
            if root is None:
                root = elem
                if root.tag.rsplit("}", 1)[-1] != "nzb":
                    return False
            if event == "end":
                elem.clear()
                root.clear()
        return root is not None
    except (ET.ParseError, ValueError, LookupError):
        return False


def _safe_filename(name: str) -> str:
    cleaned = _SAFE_NAME.sub("_", name).strip("._")
    cleaned = cleaned or "release"
    if re.fullmatch(r"(?i)(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", cleaned.split(".")[0]):
        cleaned = "_" + cleaned
    return cleaned[:120]


class _IngestContext:
    """État partagé entre le serveur et les handlers (thread-safe)."""

    def __init__(self, *, token: str, on_nzb: OnNzb, spool_dir: Path, version: str) -> None:
        self.token = token
        self.on_nzb = on_nzb
        self.spool_dir = spool_dir
        self.version = version
        self._lock = threading.Lock()
        self.spool_lock = threading.Lock()
        self._seen: dict[str, str] = {}   # dedup_key -> job_id
        self._order: list[str] = []       # FIFO des clés pour borner le cache
        self.accepted = 0
        self.duplicates = 0

    def check_and_reserve(self, dedup_key: str, job_id: str) -> str | None:
        """Atomique : si `dedup_key` déjà vu, incrémente `duplicates` et retourne le
        job_id existant. Sinon réserve la clé pour `job_id` et retourne None."""
        with self._lock:
            existing = self._seen.get(dedup_key)
            if existing is not None:
                self.duplicates += 1
                return existing
            self._seen[dedup_key] = job_id
            self._order.append(dedup_key)
            self.accepted += 1
            while len(self._order) > _DEDUP_MAX:
                old = self._order.pop(0)
                self._seen.pop(old, None)
            return None

    def release_reservation(self, dedup_key: str) -> None:
        """Annule une réservation (ex. spool échoué) pour qu'un retry repasse."""
        with self._lock:
            if self._seen.pop(dedup_key, None) is not None:
                try:
                    self._order.remove(dedup_key)
                except ValueError:
                    pass
                self.accepted -= 1


def _spool_nzb(spool_dir: Path, release_name: str, body: bytes) -> Path:
    """Écrit le NZB de façon atomique (tmp -> rename) sous un nom sûr, sans collision."""
    spool_dir.mkdir(parents=True, exist_ok=True)
    base = _safe_filename(release_name)
    if not base.lower().endswith(".nzb"):
        base = base + ".nzb"
    dest = spool_dir / base
    counter = 1
    while dest.exists() or dest.with_name(dest.name + ".part").exists():
        dest = spool_dir / f"{Path(base).stem}_{counter}.nzb"
        counter += 1
    tmp = dest.with_name(dest.name + ".part")
    with tmp.open("xb") as stream:
        stream.write(body)
    tmp.rename(dest)
    return dest


def _make_handler(ctx: _IngestContext) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        # On ne veut pas le logging par défaut sur stderr.
        def log_message(self, format: str, *args: Any) -> None:
            logger.debug("[INGEST] " + format, *args)

        def _send_json(self, code: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        timeout = 10

        def _local(self) -> bool:
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if port == 80:
                hosts.update({"127.0.0.1", "localhost"})
            supplied = self.headers.get_all("Host", [])
            origins = self.headers.get_all("Origin", [])
            if (len(supplied) != 1 or supplied[0].lower() not in hosts
                    or (origins and origins != ["http://" + supplied[0].lower()])):
                self._send_json(403, {"error": "local requests only"})
                return False
            return True

        def _authorized(self) -> bool:
            values = self.headers.get_all("Authorization", [])
            return (len(values) == 1 and values[0].isascii()
                    and hmac.compare_digest(values[0], f"Bearer {ctx.token}"))

        def do_GET(self) -> None:
            if not self._local():
                return
            if self.path.split("?", 1)[0] != "/health":
                self._send_json(404, {"error": "not found"})
                return
            self._send_json(200, {
                "status": "ok", "version": ctx.version,
            })

        def do_POST(self) -> None:
            if not self._local():
                return
            if self.path.split("?", 1)[0] != "/enqueue":
                self._send_json(404, {"error": "not found"})
                return
            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            if ("Transfer-Encoding" in self.headers
                    or len(self.headers.get_all("Content-Length", [])) != 1):
                self._send_json(400, {"error": "invalid request framing"})
                return
            if "Content-Type" in self.headers and self.headers.get_content_type() not in {
                    "application/x-nzb", "application/nzb", "application/xml",
                    "text/xml", "application/octet-stream"}:
                self._send_json(415, {"error": "expected an NZB file"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "bad content-length"})
                return
            if length <= 0 or length > _MAX_NZB_BYTES:
                self._send_json(400, {"error": "empty or oversized body"})
                return
            try:
                body = self.rfile.read(length)
            except TimeoutError:
                self._send_json(408, {"error": "request timed out"})
                return
            if len(body) != length or not _is_nzb(body):
                self._send_json(400, {"error": "incomplete or invalid NZB"})
                return

            dedup_key = self.headers.get("X-Dedup-Key", "") or uuid.uuid4().hex
            release_name = self.headers.get("X-Release-Name", "") or dedup_key
            job_id = uuid.uuid4().hex

            existing = ctx.check_and_reserve(dedup_key, job_id)
            if existing is not None:
                self._send_json(200, {"job_id": existing, "status": "duplicate"})
                return

            try:
                with ctx.spool_lock:
                    spool_path = _spool_nzb(ctx.spool_dir, release_name, body)
            except OSError as exc:
                ctx.release_reservation(dedup_key)
                logger.warning("[INGEST] spool failed: %s", exc)
                self._send_json(500, {"error": "spool failed"})
                return

            try:
                ctx.on_nzb(spool_path)
            except Exception as exc:  # le callback marshale vers Tk ; ne pas casser le handler
                ctx.release_reservation(dedup_key)
                logger.warning("[INGEST] queue callback failed")
                self._send_json(503, {"error": "queue unavailable"})
                return
            self._send_json(200, {"job_id": job_id, "status": "queued"})

    return _Handler


class IngestApiServer:
    """Serveur HTTP d'ingestion dans un thread daemon. Liaison 127.0.0.1."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        token: str,
        on_nzb: OnNzb,
        spool_dir: Path,
        version: str = __version__,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("Ingestion is restricted to 127.0.0.1")
        if not valid_token(token):
            raise ValueError("An access token is required")
        ctx = _IngestContext(
            token=token, on_nzb=on_nzb, spool_dir=Path(spool_dir), version=version
        )
        self._httpd = ThreadingHTTPServer((host, port), _make_handler(ctx))
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="IngestApi", daemon=True
        )
        self._thread.start()
        logger.info("[INGEST] listening on %s", self._httpd.server_address)

    def stop(self) -> None:
        try:
            if self._thread and self._thread.is_alive():
                self._httpd.shutdown()
        except Exception:
            pass
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        logger.info("[INGEST] stopped")
