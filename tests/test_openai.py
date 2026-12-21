import http.client
import json
import threading
import time
import unittest
from unittest import mock

from asmg import api_run, server
from tests.test_api_run import Base


class Api(Base):
    def setUp(self):
        super().setUp()
        made = []
        real = server.Server
        p = mock.patch.object(server, "Server", lambda path: made.append(real(path)) or made[-1])
        p.start()
        self.addCleanup(p.stop)
        self.made = made
        self.t = threading.Thread(target=server.serve, kwargs={"idle": 30})
        self.t.start()
        for _ in range(50):
            if server.sock_path().exists():
                break
            time.sleep(0.1)
        self.addCleanup(self.stop)

    def stop(self):
        self.made[0].shutdown()
        self.t.join(10)

    def req(self, method, path, body=None, raw=None):
        c = server._Conn(server.sock_path())
        data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
        c.request(method, path, data, {"Content-Length": str(len(data))} if data is not None else {})
        r = c.getresponse()
        text = r.read().decode()
        c.close()
        return r.status, text

    def chat(self, **kw):
        body = {"model": "asmg", "messages": [{"role": "user", "content": "write sql then write unit tests"}]}
        body.update(kw)
        code, t = self.req("POST", "/v1/chat/completions", body)
        return code, (json.loads(t) if t.startswith("{") else t)

    def test_models(self):
        code, t = self.req("GET", "/v1/models")
        ids = [m["id"] for m in json.loads(t)["data"]]
        self.assertEqual((code, ids[0]), (200, "asmg"))
        self.assertIn("sql-helper", ids)
        self.assertNotIn("probe-student", ids)   # meta nodes are not selectable

    def test_non_stream_auto_and_override(self):
        code, d = self.chat()
        self.assertEqual(code, 200)
        self.assertEqual((d["object"], d["model"], d["choices"][0]["finish_reason"]), ("chat.completion", "asmg", "stop"))
        self.assertEqual(d["usage"]["total_tokens"], 0)
        c = d["choices"][0]["message"]
        self.assertEqual(c["role"], "assistant")
        self.assertEqual(c["content"].count("out[") , 2)   # two steps, joined
        code, d = self.chat(model="doc-writer", messages=[{"role": "system", "content": "x"}, {"role": "user", "content": "first"},
                                                          {"role": "assistant", "content": "a"}, {"role": "user", "content": "last one"}])
        self.assertEqual(d["choices"][0]["message"]["content"], "out[doc-writer] last one")   # last user message only

    def test_stream_shape(self):
        code, t = self.chat(stream=True)
        self.assertEqual(code, 200)
        self.assertNotIn("event:", t)
        lines = [l for l in t.split("\n\n") if l]
        self.assertTrue(all(l.startswith("data: ") for l in lines))
        self.assertEqual(lines[-1], "data: [DONE]")
        ch = [json.loads(l[6:]) for l in lines[:-1]]
        self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in ch))
        self.assertEqual(ch[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertEqual(ch[-1]["choices"][0]["finish_reason"], "stop")
        body = "".join(c["choices"][0]["delta"].get("content", "") for c in ch)
        self.assertEqual(body.count("out["), 2)

    def test_validation(self):
        u = {"role": "user", "content": "hi"}
        bad = [dict(model=5), dict(model=""), dict(model="nope"), dict(model="probe-student"), dict(messages=[]), dict(messages="hi"),
               dict(messages=[{"role": "tool", "content": "x"}]), dict(messages=[{"role": "user", "content": ["x"]}]),
               dict(messages=[{"role": "user", "content": None}]), dict(messages=[{"role": "user", "content": "x" * 32001}]),
               dict(messages=[{"role": "assistant", "content": "x"}]), dict(messages=["x"]),
               dict(messages=[u] * 101), dict(messages=[{"role": "user", "content": "x" * 30000}] * 8),
               dict(messages=[{**u, "tool_calls": [{}]}]), dict(temperature=True), dict(temperature=3), dict(temperature="1"),
               dict(temperature=float("nan")), dict(max_tokens=True), dict(max_tokens=0), dict(max_tokens=1.5), dict(max_tokens=10**9),
               dict(n=2), dict(stream="yes"), dict(tools=[{"type": "function"}]), dict(tool_choice="auto"), dict(functions=[])]
        for kw in bad:
            code, d = self.chat(**kw)
            self.assertIn(code, (400, 404), kw)
            self.assertIn("message", d["error"], kw)   # OpenAI error shape
        self.assertEqual(self.chat(model="nope")[0], 404)
        self.assertEqual(self.chat(model="probe-student")[0], 400)
        self.assertIn("tools", self.chat(tools=[1])[1]["error"]["message"])
        self.assertEqual(self.req("POST", "/v1/chat/completions", raw=b"[1]")[0], 400)
        self.assertEqual(self.req("POST", "/v1/chat/completions", raw=b"{nope")[0], 400)
        self.assertEqual(self.chat(temperature=0.5, max_tokens=100, n=1, user="u", top_p=1)[0], 200)   # extra OpenAI fields tolerated
        self.assertFalse(api_run._lock.locked())

    def test_step_failure_is_generic_in_both_modes(self):

        def boom(*a, **k):
            raise RuntimeError("/secret/path")
        with mock.patch.object(type(self.local), "generate", boom):
            code, d = self.chat(model="doc-writer")
            self.assertEqual((code, d["error"]["message"]), (500, "step failed"))
            code, t = self.chat(model="doc-writer", stream=True)
            self.assertEqual(code, 200)
            self.assertNotIn("secret", t)
            self.assertIn('"error"', t)
            self.assertTrue(t.rstrip().endswith("data: [DONE]"))
        self.assertFalse(api_run._lock.locked())

    def test_busy_is_429_openai_shape(self):
        self.local.gate = threading.Event()
        out = []
        th = threading.Thread(target=lambda: out.append(self.chat(model="doc-writer")))
        th.start()
        for _ in range(50):
            if api_run._lock.locked():
                break
            time.sleep(0.05)
        code, d = self.chat(model="doc-writer")
        self.assertEqual(code, 429)
        self.assertEqual(d["error"]["type"], "server_error")
        self.local.gate.set()
        th.join(10)
        self.assertEqual(out[0][0], 200)
        self.assertFalse(api_run._lock.locked())

    def test_stream_disconnect_releases_lock(self):
        self.local.gate = threading.Event()
        c = server._Conn(server.sock_path())
        d = json.dumps({"model": "doc-writer", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
        c.request("POST", "/v1/chat/completions", d, {"Content-Length": str(len(d))})
        for _ in range(50):
            if api_run._lock.locked():
                break
            time.sleep(0.05)
        c.close()
        self.local.gate.set()
        for _ in range(100):
            if not api_run._lock.locked():
                break
            time.sleep(0.05)
        self.assertFalse(api_run._lock.locked())


class Ctx(unittest.TestCase):
    def test_sse_data_rejects_newline(self):
        h = mock.Mock()
        h.wfile = mock.Mock()
        emit = server.Ctx(h, None).sse_data()
        emit("[DONE]")
        emit({"a": "x\ny"})   # json escapes it
        with self.assertRaises(ValueError):
            emit("a\nevent: x")
        self.assertEqual(h.wfile.write.call_args_list[0][0][0], b"data: [DONE]\n\n")


if __name__ == "__main__":
    unittest.main()
