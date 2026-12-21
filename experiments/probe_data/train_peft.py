"""LoRA-finetune the probe student on a CUDA GPU (Talapas A100), then merge the adapter into the base model.

    python train_peft.py --data data/probe/student --out out/probe-student          # train + merge
    python train_peft.py --data data/probe/student --check                         # tokenizer-only sanity check

Needs: pip install torch "transformers>=4.46" peft. Writes OUT/adapter (LoRA) and OUT/merged (full bf16 model).
Locally, convert OUT/merged to the 4-bit MLX student with:  mlx_lm.convert --hf-path OUT/merged -q
Trained on the ORIGINAL bf16 base, not the 4-bit one, so quantisation happens after merging (re-check quality locally).
"""
import argparse
import json
import os
from pathlib import Path

# transformers 5.x defaults to downloading optimized "hub kernels" at the first step, which fails on an offline
# compute node. Set before transformers is imported. (Older transformers ignore it.)
os.environ.setdefault("USE_HUB_KERNELS", "0")

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LEN = 8704   # merge examples average 4.6k tokens (max 8.5k); a 4096 window would drop 70% of them


def encode(tok, messages, max_len=MAX_LEN):
    """{input_ids, labels} with the prompt masked out of the loss, or None if it doesn't fit.
    Over-long examples are dropped, never truncated: truncation cuts off the target."""
    prompt = tok.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
    full = prompt + messages[1]["content"] + "<|im_end|>\n"
    p, f = tok(prompt, add_special_tokens=False).input_ids, tok(full, add_special_tokens=False).input_ids
    assert f[:len(p)] == p, "prompt tokens changed when the target was appended"
    if len(f) > max_len:
        return None
    return {"input_ids": f, "labels": [-100] * len(p) + f[len(p):]}


def load(tok, path, max_len=MAX_LEN):
    rows = [json.loads(l)["messages"] for l in Path(path).read_text().splitlines() if l.strip()]
    enc = [encode(tok, m, max_len) for m in rows]
    kept = [e for e in enc if e]
    print(f"{path}: kept {len(kept)} of {len(rows)} (dropped {len(rows) - len(kept)} over {max_len} tokens)")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with train.jsonl and valid.jsonl")
    ap.add_argument("--out", default="out/probe-student")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1, help="per-device; effective batch = batch x accum")
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke tests")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke tests only; otherwise no GPU is an error")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base)
    train, valid = load(tok, Path(a.data) / "train.jsonl"), load(tok, Path(a.data) / "valid.jsonl")
    if a.check:
        ex = train[0]
        n = sum(l != -100 for l in ex["labels"])
        print(f"first example: {len(ex['input_ids'])} tokens, {n} in the loss")
        print("loss text:", repr(tok.decode([l for l in ex["labels"] if l != -100])[:200]))
        assert 0 < n < len(ex["input_ids"]) and tok.decode(ex["labels"][-2:]) .endswith("\n")
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda xs, v: xs + [v] * (n - len(xs))
        return {"input_ids": torch.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch]),
                "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
                "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch])}

    cuda = torch.cuda.is_available()
    if not cuda and not a.allow_cpu:
        raise SystemExit("torch cannot see a GPU (wrong node, or the CUDA build needs a newer driver). Not training on CPU.")
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16 if cuda else torch.float32)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    out = Path(a.out)
    total = a.max_steps if a.max_steps > 0 else int(len(train) / (a.batch * a.accum) * a.epochs)
    args = TrainingArguments(
        output_dir=str(out / "ckpt"), per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum, num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.03 * total)),  # warmup_ratio was removed in recent transformers
         bf16=cuda, logging_steps=10, eval_strategy="steps",
        eval_steps=100, save_strategy="no", report_to="none", remove_unused_columns=False)
    Trainer(model=model, args=args, train_dataset=train, eval_dataset=valid, data_collator=collate).train()
    model.save_pretrained(out / "adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(out / "merged")
    tok.save_pretrained(out / "merged")
    print("saved", out)


if __name__ == "__main__":
    main()
