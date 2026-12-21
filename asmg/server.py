"""Local orchestrator API: HTTP + JSON over a Unix socket (DESIGN_CLI sections 3-4). No network port by default.

    asmg serve [start]   run the server (foreground; background it with & or a service manager)
    asmg serve --tcp P   also listen on 127.0.0.1:P for URL-only tools; needs Authorization: Bearer <~/.asmg/token>
    asmg serve status    ask a running server
    asmg serve stop      SIGTERM the pid in ~/.asmg/asmg.pid

Routes live in a registry: a module under asmg/ (see MODULES) does `from asmg.server import route, HTTPError`
and decorates `fn(ctx) -> (status, obj) | None`. Return None only after ctx.send()/ctx.sse() already answered.
"""
import argparse
import hmac
import http.client
import importlib
import importlib.util
import json
import os
import re
import secrets
import signal
import socket
import socketserver
import sys
import threading
import time
import traceback
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from asmg import library
from asmg.home import asmg_home

IDLE_DEFAULT = 900     # seconds without a request before the server exits (ASMG_IDLE overrides)
MAX_BODY = 1 << 20     # request body cap, bytes
MODULES = ("api_run", "api_probe", "api_openai")   # route modules; a missing file is skipped, a broken one raises


def sock_path():
    return asmg_home() / "asmg.sock"


def pid_path():
    return asmg_home() / "asmg.pid"


def token_path():
    return asmg_home() / "token"


def load_token():
    """The TCP bearer token, created 0600 on first use. It persists across restarts and is never logged."""
    p = token_path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        os.chmod(p, 0o600)
        tok = p.read_text().strip()
        if len(tok) >= 32:
            return tok
        fd = os.open(p, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW)   # empty or truncated: a racing creator or a bad edit
    tok = secrets.token_urlsafe(32)
    with os.fdopen(fd, "w") as f:
        f.write(tok)
    return tok


def unencodable(s):
    """True for a str with a lone surrogate ("\\ud800"): it survives json.loads but breaks sqlite and the filesystem."""
    try:
        s.encode()
    except UnicodeEncodeError:
        return True
    return False


class HTTPError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = code, msg


TCP_ROUTES = {("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("GET", "/v1/status")}   # all the TCP listener serves
_bg = {"n": 0, "last": 0.0}   # background job threads (pull/probe): the server is not idle while one runs
_bg_lock = threading.Lock()


def bg(delta):
    """bg(1) before starting a background job thread, bg(-1) in its finally."""
    with _bg_lock:
        _bg["n"] += delta
        _bg["last"] = time.time()


ROUTES = []   # (method, compiled regex matched against the path without query, fn)


def route(method, pattern):
    rx = re.compile(pattern)

    def deco(fn):
        ROUTES.append((method, rx, fn))
        return fn
    return deco


def _load_routes():
    for m in MODULES:
        if importlib.util.find_spec(f"asmg.{m}"):
            importlib.import_module(f"asmg.{m}")


class Ctx:
    """One request. `match` is the regex match for the path; `server` is the running Server."""

    def __init__(self, handler, match):
        self.h, self.match, self.server = handler, match, handler.server

    def json(self):
        """Request body as a JSON object (capped at MAX_BODY). Raises HTTPError 400/411/413."""
        h = self.h
        if "chunked" in h.headers.get("Transfer-Encoding", "").lower():
            raise HTTPError(411, "chunked bodies not supported")
        try:
            n = int(h.headers.get("Content-Length", "0"))
        except ValueError:
            raise HTTPError(400, "bad Content-Length")
        if n < 0 or n > MAX_BODY:
            raise HTTPError(413, f"body over {MAX_BODY} bytes")
        raw = h.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise HTTPError(400, "body is not valid JSON")
        if not isinstance(body, dict):
            raise HTTPError(400, "body must be a JSON object")
        return body

    def send(self, code, obj):
        self.h.send_json(code, obj)

    def _sse_start(self):
        h = self.h
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Cache-Control", "no-store")
        h.end_headers()
        h.started = True

    def sse_data(self):
        """Raw SSE, OpenAI style: returns emit(data) writing `data: <line>` with no `event:` line. A str is sent
        as is (e.g. "[DONE]"; it must not contain a newline), anything else as JSON."""
        self._sse_start()
        h = self.h

        def emit(data):
            line = data if isinstance(data, str) else json.dumps(data)
            if "\n" in line or "\r" in line:
                raise ValueError("newline in SSE data")
            h.wfile.write(f"data: {line}\n\n".encode())
            h.wfile.flush()
        return emit

    def sse(self):
        """Start a server-sent-event stream; returns emit(event, data_dict). The response has no length, so the
        connection closing ends it. After this, errors can only close the stream, not change the status."""
        self._sse_start()
        h = self.h

        def emit(event, data):
            if not re.fullmatch(r"[a-z_]{1,32}", event):
                raise ValueError(f"bad event name {event!r}")
            h.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())   # json.dumps never emits a raw newline
            h.wfile.flush()
        return emit


class Handler(BaseHTTPRequestHandler):
    timeout = 30   # seconds a stalled client may hold a thread

    def setup(self):
        super().setup()
        self.started = False   # response bytes already sent?

    def log_message(self, *a):   # the default logger indexes client_address, which is '' on a Unix socket
        pass

    def parse_request(self):
        ok = super().parse_request()
        if ok and self.request_version == "HTTP/0.9":   # no headers are parsed for 0.9 and nothing here speaks it: just hang up
            self.close_connection = True
            return False
        return ok

    def send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.started = True
        self.wfile.write(data)

    def _tcp_guard(self):
        """TCP only: Host check (DNS rebinding), no Origin (browsers), bearer token. Raises HTTPError. The token is
        read from the header only, never from the URL."""
        hosts, origin = self.headers.get_all("Host", []), self.headers.get_all("Origin", [])
        if len(hosts) != 1 or hosts[0].lower() not in self.server.hosts:
            raise HTTPError(403, "forbidden")
        if origin:
            raise HTTPError(403, "forbidden")
        scheme, _, tok = (self.headers.get("Authorization") or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(tok.strip().encode(), self.server.token.encode()):
            raise HTTPError(401, "unauthorized")

    def _dispatch(self, method):
        if self.server.transport == "tcp":
            try:
                self._tcp_guard()   # before begin(): rejected probes do not keep the server alive
            except HTTPError as e:
                return self.send_json(e.code, {"error": e.msg})
            if (method, self.path.split("?", 1)[0]) not in TCP_ROUTES:   # a token holder may chat, not pull, probe or load
                return self.send_json(404, {"error": "not found"})
        self.server.begin()
        try:
            path, seen = self.path.split("?", 1)[0], False
            for m, rx, fn in ROUTES:
                mt = rx.fullmatch(path)
                if mt:
                    seen = True
                    if m == method:
                        out = fn(Ctx(self, mt))
                        if out is not None:
                            self.send_json(*out)
                        return
            n = self.headers.get("Content-Length", "")
            if n.isdigit() and 0 < int(n) <= 65536:   # read the unrouted body so closing does not RST the client before it sees the 404
                self.rfile.read(int(n))
            raise HTTPError(405 if seen else 404, f"no {method} endpoint {path}" if not seen else "method not allowed")
        except HTTPError as e:
            if not self.started:
                self.send_json(e.code, {"error": e.msg})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass   # client went away
        except Exception:
            traceback.print_exc(file=sys.stderr)   # details stay in the server log, not in the response
            if not self.started:
                self.send_json(500, {"error": "internal error"})
        finally:
            self.server.end()

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")


def _node(n, meta):
    return {**asdict(n), "meta": meta}


@route("GET", r"/v1/status")
def _status(ctx):
    return 200, {"ok": True, "pid": os.getpid(), "uptime_s": round(time.time() - ctx.server.started),
                 "nodes": len(library.list_nodes()),
                 **({"home": str(asmg_home())} if ctx.server.transport == "unix" else {})}


@route("GET", r"/v1/nodes")
def _nodes(ctx):
    return 200, [_node(n, m) for n, m in library.list_nodes()]


@route("GET", r"/v1/nodes/([^/]+)")
def _node_get(ctx):
    try:
        return 200, _node(*library.get_node(ctx.match[1]))
    except KeyError:
        raise HTTPError(404, f"no node {ctx.match[1]!r}")


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    transport = "unix"

    def __init__(self, path):
        self.started = self.last = time.time()
        self.active, self._lock = 0, threading.Lock()
        old = os.umask(0o177)   # socket is created 0600: only this user can connect
        try:
            super().__init__(str(path), Handler)
        finally:
            os.umask(old)

    def begin(self):
        with self._lock:
            self.active += 1
            self.last = time.time()

    def end(self):
        with self._lock:
            self.active -= 1
            self.last = time.time()

    def idle_for(self):
        with self._lock:
            with _bg_lock:
                bg_n, bg_last = _bg["n"], _bg["last"]
            return 0 if self.active or bg_n else time.time() - max(self.last, bg_last)   # a running request or job is never idle


class TCPServer(ThreadingHTTPServer):
    """Optional loopback listener. Shares the Unix server's request counters so idle time covers both."""
    transport = "tcp"

    def __init__(self, port, token, owner):
        self.owner, self.token = owner, token
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        super().__init__(("127.0.0.1", port), Handler)   # 127.0.0.1 only: there is deliberately no host option

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)   # HTTPServer.server_bind does a reverse DNS lookup
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    started = property(lambda self: self.owner.started)

    def begin(self):
        self.owner.begin()

    def end(self):
        self.owner.end()


def serve(idle=None, tcp=None):
    """Blocks until idle timeout, SIGTERM or Ctrl-C. Refuses to start if another server answers on the socket.
    tcp: optional port (1-65535) for the loopback listener."""
    if tcp is not None and (type(tcp) is not int or not 0 < tcp < 65536):
        raise ValueError("tcp port must be 1-65535")
    idle = idle if idle is not None else float(os.environ.get("ASMG_IDLE", IDLE_DEFAULT))
    _load_routes()
    path = sock_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)   # the socket's directory is private too
    if path.exists():
        try:
            _call("GET", "/v1/status")
        except OSError:
            path.unlink()   # stale socket from a crashed server
        else:
            raise RuntimeError(f"asmg server already running on {path}")
    srv, tcp_srv, tcp_t = Server(path), None, None

    def stop_all():
        srv.shutdown()
        if tcp_srv:
            tcp_srv.shutdown()
    stop = lambda *a: threading.Thread(target=stop_all).start()   # shutdown() blocks if called on the serving thread

    def watch():
        while srv.idle_for() < idle:
            time.sleep(min(1, idle / 4))
        stop_all()
    try:
        pid_path().write_text(str(os.getpid()))
        if tcp:
            tcp_srv = TCPServer(tcp, load_token(), srv)
            tcp_t = threading.Thread(target=tcp_srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
            tcp_t.start()
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, stop)
        threading.Thread(target=watch, daemon=True).start()
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if tcp_t:
            tcp_srv.shutdown()   # safe once serve_forever has started (or is about to): it returns after the loop exits
            tcp_t.join()
        if tcp_srv:
            tcp_srv.server_close()
        srv.server_close()
        path.unlink(missing_ok=True)
        pid_path().unlink(missing_ok=True)


class _Conn(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost")
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(self.path)


def _call(method, path):
    c = _Conn(sock_path())
    try:
        c.request(method, path)
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="asmg serve")
    ap.add_argument("op", nargs="?", default="start", choices=["start", "status", "stop"])
    ap.add_argument("--tcp", type=int, metavar="PORT", help="also listen on 127.0.0.1:PORT (bearer token in ~/.asmg/token)")
    a = ap.parse_args(argv)
    if a.tcp is not None and (a.op != "start" or not 0 < a.tcp < 65536):
        ap.error("--tcp takes a port 1-65535 and only applies to start")
    if a.op == "start":
        serve(tcp=a.tcp)
    elif a.op == "status":
        try:
            print(json.dumps(_call("GET", "/v1/status")[1], indent=2))
        except OSError:
            raise SystemExit("asmg server is not running")
    else:
        try:   # ask the socket who is serving: a pid file left by a crash may name an unrelated process
            st = _call("GET", "/v1/status")[1]
            pid = st["pid"]
            if st.get("ok") is not True or type(pid) is not int or pid <= 1:
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            pid_path().unlink(missing_ok=True)
            raise SystemExit("asmg server is not running")
        os.kill(pid, signal.SIGTERM)


if __name__ == "__main__":
    from asmg.server import main   # run as __main__ this file is a second copy; routes register on the imported one
    main()
