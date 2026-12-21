"""Local inference via mlx-lm (macOS). mlx is imported lazily so the package works without it."""
import gc
import time
from dataclasses import dataclass
from typing import Any

from asmg.backend import Reply


@dataclass
class Handle:
    model: Any
    tokenizer: Any
    weights_bytes: int
    load_seconds: float
    tokens_per_second: float = 0.0  # updated by each generate()


def _active_bytes() -> int:
    import mlx.core as mx
    return getattr(mx, "get_active_memory", None) and mx.get_active_memory() or 0


class MLXBackend:
    def load(self, node, adapter_path: str | None = None) -> Handle:
        """Load node.model_ref. The adapter defaults to library/<id>/<version>/adapter if that folder exists."""
        import mlx_lm
        if adapter_path is None:
            from asmg.library import library_dir
            d = library_dir() / node.id / node.version / "adapter"
            adapter_path = str(d) if d.is_dir() else None
        before, start = _active_bytes(), time.time()
        model, tok = mlx_lm.load(node.model_ref, adapter_path=adapter_path)
        # ponytail: weights_bytes is the active-memory delta, so it is off if other MLX work runs meanwhile
        return Handle(model, tok, max(_active_bytes() - before, 0), time.time() - start)

    def generate(self, handle: Handle, prompt: str, max_tokens: int = 1000, temperature: float = 0.0) -> Reply:
        import mlx_lm
        from mlx_lm.sample_utils import make_sampler
        tok = handle.tokenizer
        if getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
        start = time.time()
        text = mlx_lm.generate(handle.model, tok, prompt=prompt, max_tokens=max_tokens,
                               sampler=make_sampler(temp=temperature))
        seconds = time.time() - start
        if seconds > 0:
            handle.tokens_per_second = len(tok.encode(text)) / seconds
        return Reply(text, 0.0, seconds)

    def unload(self, handle: Handle) -> None:
        handle.model = handle.tokenizer = None
        gc.collect()
        import mlx.core as mx
        clear = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
        if clear:
            clear()


def measured(handle: Handle) -> dict:
    """Fields to copy onto ModelNode after a real load and generate."""
    return {"weights_bytes": handle.weights_bytes, "load_seconds": handle.load_seconds,
            "tokens_per_second": handle.tokens_per_second}
