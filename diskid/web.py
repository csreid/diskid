"""A small web UI for diskid's queue: what ARM is doing, what's ready, what's unsure.

`diskid ui` serves one page plus a JSON API from the standard library's HTTP
server (no extra dependencies). The page polls `/api/overview` and offers:

    Approve   move a ready plan's files into the library (never overwrites)
    Re-run    re-identify one unsure file with more samples (background job)
    Inspect   why a file got its verdict: top matches, clip transcripts
    Label     record a hand-checked episode for calibration

Safety. Approving sends back the `signature` of the moves the page showed; the
server refuses if the plan's moves are any different now (a file vanished, a
target appeared) or if any confident file scores below `apply_min_score`.
Off loopback a token (`DISKID_UI_TOKEN`) is required; the browser trades it for
an HttpOnly, SameSite=Strict cookie. Every POST must be JSON and carry an
`X-Diskid` header, which a cross-site form can't send. On loopback without a
token, the Host header must be a loopback name (DNS-rebinding guard).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any

from . import cache, calibration, queries
from .eventlog import EventLog
from .jobs import RerunManager

log = logging.getLogger("diskid.ui")

COOKIE = "diskid_session"
LOOPBACK_NAMES = ("127.0.0.1", "::1", "localhost")
MAX_BODY = 16 * 1024


@dataclass
class UiContext:
    state_dir: Path
    folders: list[Path]
    reruns: RerunManager
    arm_db: Path | None = None
    apply_min_score: float = 0.99
    calibration_log: Path | None = None
    token: str | None = None
    apply_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def events(self) -> EventLog:
        return EventLog(self.state_dir / "events.jsonl")

    def session_value(self) -> str:
        """What the cookie holds: derived from the token, so the cookie isn't the token itself."""
        assert self.token
        return hmac.new(self.token.encode(), b"diskid-ui-session", hashlib.sha256).hexdigest()


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def is_loopback(host: str) -> bool:
    return host in LOOPBACK_NAMES


# --- the API, independent of HTTP plumbing ---------------------------------------------

def overview(ctx: UiContext) -> dict[str, Any]:
    q = queries.queue(ctx.state_dir, ctx.folders, ctx.arm_db, ctx.apply_min_score)
    events = queries.recent_events(ctx.state_dir)
    return dict(
        **q,
        uncertain=queries.uncertain_files(ctx.state_dir, limit=50),
        reruns=ctx.reruns.recent(10),
        watcher=queries.watcher_busy(events),
        events=[dict(ts=e.get("ts"), kind=e["event"], text=queries.describe_event(e))
                for e in events[:25]],
        apply_min_score=ctx.apply_min_score,
    )


def file_info(ctx: UiContext, fid: str) -> dict[str, Any]:
    plan, idx, entry = queries.get_entry(ctx.state_dir, fid)
    obs = queries.find_observation(ctx.calibration_log, entry.get("calibration_id"))
    info = queries.file_detail(plan, idx, entry, obs, queries.context_for(ctx.state_dir))
    info["can_label"] = bool(entry.get("calibration_id") and ctx.calibration_log)
    return info


def apply(ctx: UiContext, plan_id: str, signature: str) -> dict[str, Any]:
    with ctx.apply_lock:
        plan = queries.get_plan(ctx.state_dir, plan_id)
        info = queries.plan_moves(plan, ctx.apply_min_score)
        if info["blocked"]:
            raise ApiError(409, "Some files score below the minimum; re-run them first: "
                           + "; ".join(info["blocked"]))
        if not info["moves"]:
            raise ApiError(409, "Nothing left to move in this plan.")
        if info["signature"] != signature:
            raise ApiError(409, "The files changed since the page loaded. Look again and retry.")
        results = cache.apply_plan(plan, ctx.events, ctx.calibration_log, arm_db=ctx.arm_db)
        moved = sum(r["renamed"] for r in results)
        ctx.events.write("ui_apply", plan=plan["id"], moved=moved, total=len(results))
        log.info("applied plan %s: moved %d file(s)", plan["id"], moved)
        skipped = [f"{Path(r['file']).name}: {r['reason']}" for r in results
                   if not r["renamed"] and r["reason"] != "not confident"]
        return dict(moved=moved, skipped=skipped)


def rerun(ctx: UiContext, fid: str, clips: Any) -> dict[str, Any]:
    if not isinstance(clips, int) or isinstance(clips, bool):
        raise ApiError(400, "clips must be a whole number")
    return ctx.reruns.submit(fid, clips)


def label(ctx: UiContext, fid: str, episode: Any) -> dict[str, Any]:
    m = re.fullmatch(r"[Ss](\d+)[Ee](\d+)", str(episode).strip())
    if not m:
        raise ApiError(400, "Episode must look like S02E06.")
    _, _, entry = queries.get_entry(ctx.state_dir, fid)
    obs = entry.get("calibration_id")
    if not obs or ctx.calibration_log is None:
        raise ApiError(409, "No calibration record exists for that file.")
    code = (int(m[1]), int(m[2]))
    calibration.write_label(ctx.calibration_log, obs, code, "manual")
    return dict(labelled=f"S{code[0]:02d}E{code[1]:02d}")


# --- HTTP -------------------------------------------------------------------------------

_ROUTES_GET = [
    (re.compile(r"^/api/overview$"), lambda ctx, m, body: overview(ctx)),
    (re.compile(r"^/api/files/([^/]+)$"), lambda ctx, m, body: file_info(ctx, m[1])),
]
_ROUTES_POST = [
    (re.compile(r"^/api/plans/([^/]+)/apply$"),
     lambda ctx, m, body: apply(ctx, m[1], str(body.get("signature", "")))),
    (re.compile(r"^/api/files/([^/]+)/rerun$"),
     lambda ctx, m, body: rerun(ctx, m[1], body.get("clips", 20))),
    (re.compile(r"^/api/files/([^/]+)/label$"),
     lambda ctx, m, body: label(ctx, m[1], body.get("episode", ""))),
]


def _page() -> bytes:
    return resources.files("diskid").joinpath("static/index.html").read_bytes()


def make_handler(ctx: UiContext):
    class Handler(BaseHTTPRequestHandler):
        server_version = "diskid"
        sys_version = ""

        def log_message(self, fmt, *args):  # quiet: only errors go to the log
            pass

        # -- helpers
        def _send(self, status: int, body: bytes, ctype: str, headers: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: Any, headers: dict | None = None):
            self._send(status, json.dumps(data, default=str).encode(),
                       "application/json", headers)

        def _error(self, status: int, message: str):
            self._json(status, {"error": message})

        def _host_ok(self) -> bool:
            if ctx.token:
                return True
            host = (self.headers.get("Host") or "").strip()
            name = host[1:].split("]")[0] if host.startswith("[") else host.rsplit(":", 1)[0]
            return is_loopback(name)

        def _authed(self) -> bool:
            if not ctx.token:
                return True
            got = self.headers.get("Authorization", "")
            if got[:7].lower() == "bearer " and hmac.compare_digest(
                    got[7:].strip().encode(), ctx.token.encode()):
                return True
            jar = SimpleCookie()
            try:
                jar.load(self.headers.get("Cookie", ""))
            except Exception:  # noqa: BLE001 -- a malformed cookie is just "no cookie"
                return False
            c = jar.get(COOKIE)
            return bool(c) and hmac.compare_digest(c.value.encode(), ctx.session_value().encode())

        def _body(self) -> dict:
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                raise ApiError(415, "expected application/json")
            if not self.headers.get("X-Diskid"):
                raise ApiError(403, "missing X-Diskid header")
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ApiError(413, "request too large")
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                raise ApiError(400, "body is not JSON") from None
            if not isinstance(data, dict):
                raise ApiError(400, "body must be a JSON object")
            return data

        def _dispatch(self, routes, body):
            path = self.path.split("?", 1)[0]
            for pattern, fn in routes:
                m = pattern.match(path)
                if m:
                    return self._json(200, fn(ctx, m, body))
            self._error(404, "not found")

        # -- verbs
        def do_GET(self):
            if not self._host_ok():
                return self._error(421, "unexpected Host header")
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self._send(200, _page(), "text/html; charset=utf-8", {
                    "Content-Security-Policy":
                        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                        "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'"})
            if not self._authed():
                return self._error(401, "token required")
            self._handle(_ROUTES_GET, {})

        def do_POST(self):
            if not self._host_ok():
                return self._error(421, "unexpected Host header")
            try:
                body = self._body()
            except ApiError as e:
                return self._error(e.status, str(e))
            if self.path == "/api/login":
                if not ctx.token:
                    return self._json(200, {"ok": True})
                if not hmac.compare_digest(str(body.get("token", "")).encode(),
                                           ctx.token.encode()):
                    log.warning("bad login token from %s", self.client_address[0])
                    return self._error(401, "wrong token")
                cookie = (f"{COOKIE}={ctx.session_value()}; Path=/; HttpOnly; "
                          "SameSite=Strict; Max-Age=2592000")
                return self._json(200, {"ok": True}, {"Set-Cookie": cookie})
            if not self._authed():
                return self._error(401, "token required")
            self._handle(_ROUTES_POST, body)

        def _handle(self, routes, body):
            try:
                self._dispatch(routes, body)
            except ApiError as e:
                self._error(e.status, str(e))
            except queries.LookupFailed as e:
                self._error(404, str(e))
            except Exception as e:  # noqa: BLE001 -- keep serving; say what broke
                log.exception("error handling %s %s", self.command, self.path.split("?")[0])
                self._error(500, f"{type(e).__name__}: {e}")

    return Handler


def make_server(ctx: UiContext, host: str, port: int) -> ThreadingHTTPServer:
    """The HTTP server to run. Refuses a non-loopback bind without a token."""
    if not ctx.token and not is_loopback(host):
        raise ValueError(
            f"refusing to listen on {host} without a token: Approve moves files. "
            "Set DISKID_UI_TOKEN.")
    server = ThreadingHTTPServer((host, port), make_handler(ctx))
    server.daemon_threads = True
    return server
