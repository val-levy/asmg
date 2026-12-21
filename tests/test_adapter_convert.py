import json
import tempfile
import unittest
from pathlib import Path

try:
    import mlx.core as mx
except ImportError:
    mx = None

from asmg.adapter_convert import convert


@unittest.skipIf(mx is None, "mlx not installed")
class TestConvert(unittest.TestCase):
    def test_transposes_renames_and_scales(self):
        with tempfile.TemporaryDirectory() as d:
            peft, out = Path(d, "peft"), Path(d, "out")
            peft.mkdir()
            n = "base_model.model.model.layers.%d.self_attn.q_proj.lora_%s.weight"
            w = {n % (i, "A"): mx.arange(4 * 6).reshape(4, 6).astype(mx.bfloat16) for i in (0, 1)}   # (r, in)
            w |= {n % (i, "B"): mx.ones((5, 4)) for i in (0, 1)}                                     # (out, r)
            mx.save_safetensors(str(peft / "adapter_model.safetensors"), w)
            (peft / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}))
            cfg = convert(peft, out)
            got = mx.load(str(out / "adapters.safetensors"))
        self.assertEqual(cfg["num_layers"], 2)
        self.assertEqual(cfg["lora_parameters"], {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj"]})
        self.assertEqual(got["model.layers.1.self_attn.q_proj.lora_a"].shape, (6, 4))   # (in, r)
        self.assertEqual(got["model.layers.1.self_attn.q_proj.lora_b"].shape, (4, 5))   # (r, out)
        # PEFT A[r, i] = r*6 + i, so mlx a[i, r] must be the same number: a[2, 1] = 1*6 + 2
        self.assertEqual(got["model.layers.0.self_attn.q_proj.lora_a"][2, 1].item(), 8)

    def test_rejects_dora(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "use_dora": True}))
            with self.assertRaises(ValueError):
                convert(d, Path(d, "o"))


if __name__ == "__main__":
    unittest.main()
