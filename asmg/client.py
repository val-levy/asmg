"""API client for the local orchestrator: JSON over the Unix socket, autostarting the server (DESIGN_CLI sections 3-4)."""
import http.client
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from asmg.home import asmg_home, ensure_home

TIMEOUT = 120      # seconds per socket operation (connect, send, each read); a model load can be slow
START_WAIT = 10    # seconds to wait for a freshly spawned server's socket
MAX_LINE = 1 << 20  # longest SSE line accepted


def _sock():
    return asmg_home() / "asmg.sock"   # same file server.sock_path() binds


class _Conn(http.client.HTTPConnection):
    def __init__(self, timeout):
        super().__init__("localhost", timeout=timeout)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(_sock()))


def _request(method, path, body, timeout):
    """Returns (connection, response); caller closes the connection."""
    data = None if body is None else json.dumps(body).encode()
    c = _Conn(timeout)
    try:
        c.request(method, path, body=data, headers={"Content-Type": "application/json"} if data is not None else {})
        return c, c.getresponse()
    except BaseException:
        c.close()
        raise


def _alive():
    try:
        c, r = _request("GET", "/v1/status", None, 2)
    except (OSError, http.client.HTTPException):
        return False
    try:
        r.read()
        return r.status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        c.close()


def _pid_dead(p):
    if p < 2:   # 0 would signal our own process group; junk either way
        return True
    try:
        os.kill(p, 0)
    except (ProcessLookupError, OverflowError):   # OverflowError: too large to be a pid
        return True
    except OSError:   # EPERM: exists, someone else's
        return False
    return False


def _stale(lock):
    """A lock is stale if its owner pid is gone, or it never got a pid and is old (owner died between create and write)."""
    try:
        txt = lock.read_text()
        if txt.strip().isdigit():
            return int(txt) if _pid_dead(int(txt)) else None
        return txt if time.time() - lock.stat().st_mtime > 5 else None
    except (OSError, ValueError):
        return None


def _spawn(home):
    root = str(Path(__file__).resolve().parent.parent)
    log = os.open(home / "server.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        # ponytail: -m asmg.cli serve, not -m asmg.server: run as __main__ the server module would be loaded twice and
        # route modules would register on the copy the handler never reads.
        subprocess.Popen([sys.executable, "-m", "asmg.cli", "serve"], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         start_new_session=True, cwd=home, env={**os.environ, "ASMG_HOME": str(home), "PYTHONPATH": root})
    finally:
        os.close(log)


def ensure_server():
    """Make sure a server answers on the socket, starting one if needed. Raises RuntimeError if it cannot."""
    if _alive():
        return
    home = ensure_home()
    lock = home / "server.lock"
    deadline = time.time() + START_WAIT + 5
    while time.time() < deadline:
        if _alive():
            return
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            seen = _stale(lock)
            if seen is not None:   # ponytail: unlink can race another recovering client; a second server then refuses to start (serve() checks the socket)
                try:
                    if lock.read_text() == str(seen):
                        lock.unlink()
                except OSError:
                    pass
            else:
                time.sleep(0.1)
            continue
        try:
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            fd = None
            if not _alive():
                _spawn(home)
                end = time.time() + START_WAIT
                while time.time() < end and not _alive():
                    time.sleep(0.1)
                if not _alive():
                    raise RuntimeError(f"asmg server did not start within {START_WAIT}s; see {home / 'server.log'}")
            return
        finally:
            if fd is not None:
                os.close(fd)
            lock.unlink(missing_ok=True)
    raise RuntimeError("timed out waiting for another client to start the asmg server")


def _err(r, raw):
    try:
        msg = json.loads(raw).get("error")
    except (ValueError, AttributeError):
        msg = None
    return f"HTTP {r.status}: {msg if isinstance(msg, str) else 'request failed'}"


def call(method, path, body=None):
    """One JSON request -> (status, obj). Autostarts the server."""
    ensure_server()
    try:
        c, r = _request(method, path, body, TIMEOUT)
        try:
            raw = r.read()
        finally:
            c.close()
    except (OSError, http.client.HTTPException) as e:
        raise RuntimeError(f"asmg server request failed: {type(e).__name__}") from None
    try:
        return r.status, json.loads(raw)
    except ValueError:
        raise RuntimeError(f"asmg server sent a non-JSON reply (HTTP {r.status})") from None


def stream(method, path, body=None):
    """Yield (event, data_dict) from a text/event-stream response. Non-200 raises RuntimeError."""
    ensure_server()
    try:
        c, r = _request(method, path, body, TIMEOUT)
    except (OSError, http.client.HTTPException) as e:
        raise RuntimeError(f"asmg server request failed: {type(e).__name__}") from None
    try:
        if r.status != 200:
            raise RuntimeError(_err(r, r.read(MAX_LINE)))
        event = None
        while True:
            line = r.fp.readline(MAX_LINE + 1)
            if len(line) > MAX_LINE:
                raise RuntimeError("asmg server sent an oversized event line")
            if not line:
                return
            line = line.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                try:
                    data = json.loads(line[5:])
                except ValueError:
                    raise RuntimeError("asmg server sent a malformed event") from None
                if not isinstance(data, dict) or event is None:
                    raise RuntimeError("asmg server sent a malformed event")
                yield event, data
                event = None
    except (OSError, http.client.HTTPException) as e:
        raise RuntimeError(f"asmg server stream failed: {type(e).__name__}") from None
    finally:
        c.close()
