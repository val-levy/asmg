"""Convert a PEFT LoRA adapter (what train_peft.py saves) to the mlx-lm adapter format (what MLXBackend loads).

    python3 -m asmg.adapter_convert <peft adapter dir> <out dir>

PEFT stores lora_A as (r, in) and lora_B as (out, r) and scales the update by alpha/r; mlx-lm stores
lora_a as (in, r) and lora_b as (r, out) and calls the scale `scale`. Same math, transposed.
Only mlx is needed (it reads bf16, which numpy cannot).
"""
import json
import re
import sys
from pathlib import Path

PEFT_KEY = re.compile(r"base_model\.model\.(.+)\.lora_([AB])\.weight")


def convert(peft_dir: str | Path, out_dir: str | Path) -> dict:
    import mlx.core as mx
    peft_dir, out_dir = Path(peft_dir), Path(out_dir)
    cfg = json.loads((peft_dir / "adapter_config.json").read_text())
    if cfg.get("use_dora") or cfg.get("use_rslora"):
        raise ValueError("only plain LoRA adapters are supported (no DoRA / rsLoRA)")
    weights, out = mx.load(str(peft_dir / "adapter_model.safetensors")), {}
    for k, w in weights.items():
        m = PEFT_KEY.fullmatch(k)
        if not m:
            raise ValueError(f"unexpected adapter weight name: {k}")
        out[f"{m.group(1)}.lora_{m.group(2).lower()}"] = w.T
    modules = {k.rsplit(".", 1)[0] for k in out}
    layers = {int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in modules}
    config = {"fine_tune_type": "lora", "num_layers": max(layers) + 1,
              "lora_parameters": {"rank": cfg["r"], "scale": cfg["lora_alpha"] / cfg["r"], "dropout": 0.0,
                                  "keys": sorted({re.sub(r".*layers\.\d+\.", "", m) for m in modules})}}
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), out)
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return config


if __name__ == "__main__":
    print(json.dumps(convert(sys.argv[1], sys.argv[2]), indent=2))
