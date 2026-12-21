import io
import json
import os
import tempfile
import unittest
from unittest import mock

from asmg import mcp


def drive(lines, **kw):
    """Run the real loop over in-memory streams; returns the decoded reply lines."""
    out = io.StringIO()
    mcp.main(io.StringIO("".join(lines)), out)
    return [json.loads(x) for x in out.getvalue().splitlines()]


def req(id, method, params=None):
    return json.dumps({"jsonrpc": "2.0", "id": id, "method": method, **({} if params is None else {"params": params})}) + "\n"


def call(id, name, args):
    return req(id, "tools/call", {"name": name, "arguments": args})


class Client:
    """Stub for asmg.client."""
    calls = []

    @staticmethod
    def call(method, path, body=None):
        Client.calls.append((method, path, body))
        if path == "/v1/nodes":
            return 200, [{"id": "py\x1b[31m", "version": "1", "domain": "code", "model_ref": "m"}]
        if path == "/v1/plan":
            return 200, {"steps": []}
        if path == "/v1/probe":
            return 202, {"job": "j1"}
        if path == "/v1/jobs/j1":
            return 200, Client.job.pop(0)
        return 404, {"error": "nope"}

    job = []

    @staticmethod
    def stream(method, path, body=None):
        Client.calls.append((method, path, body))
        yield "plan", {"x": 1}
        yield "step_output", {"node": "n", "text": "hello\x00\x1b[2Jworld"}
        yield "done", {"status": "ok"}


class McpTest(unittest.TestCase):
    def setUp(self):
        Client.calls = []
        Client.job = [{"state": "running"}, {"state": "done", "result": {"covered": []}}]
        p = mock.patch.object(mcp, "client", Client)
        p.start()
        self.addCleanup(p.stop)
        q = mock.patch.object(mcp, "POLL_EVERY", 0)
        q.start()
        self.addCleanup(q.stop)

    def text(self, r):
        return r["result"]["content"][0]["text"]

    def test_protocol(self):
        r = drive([req(1, "initialize", {"protocolVersion": "2024-11-05"}), '{"jsonrpc":"2.0","method":"notifications/initialized"}\n',
                   req(2, "ping"), req(3, "initialize", {"protocolVersion": "1999-01-01"}), req(4, "tools/list"), req(5, "nope")])
        self.assertEqual([x["id"] for x in r], [1, 2, 3, 4, 5])   # the notification got no reply
        self.assertEqual(r[0]["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(r[0]["result"]["capabilities"], {"tools": {}})
        self.assertEqual(r[2]["result"]["protocolVersion"], mcp.VERSIONS[0])
        self.assertEqual({t["name"] for t in r[3]["result"]["tools"]}, {"asmg_nodes", "asmg_plan", "asmg_run", "asmg_probe"})
        self.assertEqual(r[4]["error"]["code"], -32601)

    def test_malformed_never_crashes(self):
        junk = ["not json\n", "[1,2]\n", "42\n", "null\n", '{"jsonrpc":"2.0","id":true,"method":"ping"}\n', '{"jsonrpc":"2.0","id":1,"method":5}\n',
                '{"jsonrpc":"2.0","id":2,"method":"ping","params":[1]}\n', '{"jsonrpc":"1.0","id":3,"method":"ping"}\n', "[" * 100000 + "\n",
                "\n", '{"jsonrpc":"2.0","method":"nope"}\n', '{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":5}}\n',
                '{"jsonrpc":"2.0","id":10,"method":"tools/call","params":"x"}\n']
        r = drive(junk + [req(99, "ping")])
        self.assertEqual(r[-1], {"jsonrpc": "2.0", "id": 99, "result": {}})
        self.assertEqual(r[0]["error"]["code"], -32700)
        self.assertTrue(all("error" in x for x in r[:-1]))
        self.assertEqual([x["error"]["code"] for x in r[-3:-1]], [-32602, -32602])
        self.assertEqual(Client.calls, [])

    def test_oversized_line(self):
        with mock.patch.object(mcp, "MAX_LINE", 100):
            r = drive(["x" * 350 + "\n", req(1, "ping")])
        self.assertEqual(r[0]["error"]["code"], -32700)
        self.assertEqual(r[1]["id"], 1)

    def test_bad_args_rejected_before_any_call(self):
        bad = [("asmg_plan", {}), ("asmg_plan", {"message": ""}), ("asmg_plan", {"message": 5}), ("asmg_plan", {"message": True}),
               ("asmg_plan", {"message": "x" * 32001}), ("asmg_plan", {"message": "hi", "extra": 1}), ("asmg_plan", {"message": "a\0b"}),
               ("asmg_run", {"message": "hi", "node": 1}), ("asmg_nodes", {"x": 1}), ("asmg_probe", {"path": ["."]}), ("asmg_pull", {"repo": "a/b"}),
               ("asmg_plan", [])]
        r = drive([call(i, n, a) for i, (n, a) in enumerate(bad)])
        self.assertTrue(all(x["error"]["code"] == -32602 for x in r), r)
        self.assertEqual(Client.calls, [])

    def test_no_pull_tool(self):
        self.assertNotIn("asmg_pull", mcp.TOOLS)

    def test_nodes_plan_run(self):
        r = drive([call(1, "asmg_nodes", {}), call(2, "asmg_plan", {"message": "hi"}), call(3, "asmg_run", {"message": "hi", "node": "py"})])
        for x in r:
            self.assertTrue(self.text(x).startswith(mcp.NOTICE))
            self.assertFalse(x["result"]["isError"])
            self.assertNotIn("\x1b", self.text(x))
        self.assertIn("hello??[2Jworld", self.text(r[2]))
        self.assertEqual(Client.calls[-1], ("POST", "/v1/run", {"message": "hi", "node": "py"}))

    def test_output_cap(self):
        big = {"x": "a" * 50000}
        with mock.patch.object(Client, "call", staticmethod(lambda *a: (200, big))):
            r = drive([call(1, "asmg_plan", {"message": "hi"})])
        self.assertLessEqual(len(self.text(r[0])), mcp.MAX_OUT)
        self.assertIn("truncated", self.text(r[0]))

    def test_client_errors_are_tool_errors(self):
        def boom(*a):
            raise RuntimeError("asmg server request failed: OSError")
        with mock.patch.object(Client, "call", staticmethod(boom)):
            r = drive([call(1, "asmg_plan", {"message": "hi"})])
        self.assertTrue(r[0]["result"]["isError"])
        self.assertTrue(self.text(r[0]).startswith(mcp.NOTICE))
        with mock.patch.object(Client, "call", staticmethod(lambda *a: 1 / 0)):
            r = drive([call(1, "asmg_plan", {"message": "hi"}), req(2, "ping")])
        self.assertIn("tool failed", self.text(r[0]))
        self.assertNotIn("division", json.dumps(r))
        self.assertEqual(r[1]["id"], 2)

    def test_probe_confined_to_cwd(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as outside:
            d, outside = os.path.realpath(d), os.path.realpath(outside)
            os.mkdir(os.path.join(d, "sub"))
            os.symlink(outside, os.path.join(d, "link"))
            old = os.getcwd()
            os.chdir(d)
            try:
                for ok in (".", "sub", os.path.join(d, "sub"), d):
                    Client.calls, Client.job = [], [{"state": "done", "result": {"covered": []}}]
                    r = drive([call(1, "asmg_probe", {"path": ok})])
                    self.assertFalse(r[0]["result"]["isError"], ok)
                    self.assertTrue(r[0]["result"]["isError"] is False and Client.calls[0][2] == {"path": os.path.realpath(ok)})
                for bad in ("..", outside, "link", "sub/../..", "/", "nonexistent", os.path.join(d, "link", "x")):
                    Client.calls = []
                    r = drive([call(1, "asmg_probe", {"path": bad})])
                    self.assertTrue(r[0]["result"]["isError"], bad)
                    self.assertEqual(Client.calls, [], bad)
            finally:
                os.chdir(old)

    def test_probe_polls_and_times_out(self):
        with tempfile.TemporaryDirectory() as d:
            old = os.getcwd()
            os.chdir(d)
            try:
                r = drive([call(1, "asmg_probe", {"path": "."})])
                self.assertIn("covered", self.text(r[0]))
                Client.job = [{"state": "running"}] * 50
                with mock.patch.object(mcp, "POLL_TIMEOUT", 0):
                    r = drive([call(1, "asmg_probe", {"path": "."})])
                self.assertTrue(r[0]["result"]["isError"])
                Client.job = [{"state": "error", "error": "probe failed (X)"}]
                r = drive([call(1, "asmg_probe", {"path": "."})])
                self.assertTrue(r[0]["result"]["isError"])
            finally:
                os.chdir(old)

    def test_eof_and_closed_pipe(self):
        self.assertEqual(drive([]), [])

        class Dead(io.StringIO):
            def write(self, s):
                raise BrokenPipeError
        mcp.main(io.StringIO(req(1, "ping") + req(2, "ping")), Dead())   # returns instead of raising


if __name__ == "__main__":
    unittest.main()
