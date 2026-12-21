import sys
import types
import unittest
from unittest import mock

from asmg.graph import ModelNode


class MLXBackendTest(unittest.TestCase):
    def test_load_generate_unload_with_fake_mlx(self):
        mem, cleared, seen = [0], [], {}
        core = types.ModuleType("mlx.core")
        core.get_active_memory = lambda: mem[0]
        core.clear_cache = lambda: cleared.append(1)
        mlx = types.ModuleType("mlx"); mlx.core = core
        lm = types.ModuleType("mlx_lm")
        def load(ref, adapter_path=None):
            mem[0] = 500; seen["load"] = (ref, adapter_path)
            return object(), types.SimpleNamespace(chat_template=None, encode=lambda t: t.split())
        lm.load = load
        lm.generate = lambda m, t, prompt, max_tokens, sampler: "a b c"
        su = types.ModuleType("mlx_lm.sample_utils"); su.make_sampler = lambda temp: None
        fakes = {"mlx": mlx, "mlx.core": core, "mlx_lm": lm, "mlx_lm.sample_utils": su}
        with mock.patch.dict(sys.modules, fakes):
            from asmg.mlx_backend import MLXBackend, measured
            b = MLXBackend()
            h = b.load(ModelNode(id="x", version="1", model_ref="org/m"), adapter_path="/ad")
            r = b.generate(h, "hi")
            b.unload(h)
        self.assertEqual(seen["load"], ("org/m", "/ad"))
        self.assertEqual((r.text, r.cost), ("a b c", 0.0))
        self.assertEqual(measured(h)["weights_bytes"], 500)
        self.assertGreaterEqual(h.tokens_per_second, 0)
        self.assertEqual((h.model, cleared), (None, [1]))


if __name__ == "__main__":
    unittest.main()
