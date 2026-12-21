"""Step 4: train a small student on teacher labels, then grade it on the test set.

    python student.py anthropic/claude-sonnet-5.5 --n 100
    python student.py anthropic/claude-sonnet-5.5 --n 0      # zero-shot student, no training

Run label.py first for the same teacher. Use the project venv's python (it has mlx-lm).
Everything here runs on your Mac, so it costs time but no dollars.
Teacher cost is read from the label cache, not paid again.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import time

import common


# mlx-lm's trainer doesn't report peak memory, so we run its main() and print MLX's own peak afterwards.
RUN_LORA_AND_REPORT_MEMORY = (
    "import mlx.core as mx; from mlx_lm.lora import main; main(); "
    "print(f'PEAK_GB {mx.get_peak_memory() / 1e9:.2f}')"
)


def write_training_files(run_dir, train_rows, valid_rows, labels):
    """mlx-lm wants train.jsonl and valid.jsonl of chat messages. The student learns from teacher labels only."""
    def example(row, answer):
        answer = {f: answer.get(f, "") for f in common.FIELDS}
        return {"messages": [
            {"role": "user", "content": common.build_prompt(row["words"])},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ]}

    train = [example(row, labels[row["id"]]["label"]) for row in train_rows]
    # valid.jsonl is only used to print a loss number during training. It never updates the weights.
    valid = [example(row, row["gold"]) for row in valid_rows[:10]]
    common.write_jsonl(run_dir / "train.jsonl", train)
    common.write_jsonl(run_dir / "valid.jsonl", valid)


def train_student(args, run_dir, n_examples):
    """Fine-tune with LoRA. Returns (seconds, peak memory in GB, iterations)."""
    from huggingface_hub import snapshot_download
    snapshot_download(args.model)  # download first, so download time doesn't count as training time

    iters = math.ceil(n_examples * args.epochs / args.batch_size)
    command = [
        sys.executable, "-c", RUN_LORA_AND_REPORT_MEMORY, "--train",
        "--model", args.model,
        "--data", str(run_dir),
        "--adapter-path", str(run_dir / "adapters"),
        "--iters", str(iters),
        "--batch-size", str(args.batch_size),
        "--learning-rate", "1e-4",
        "--num-layers", "8",
        "--max-seq-length", "2048",
        "--mask-prompt",       # only learn from the answer, not the receipt text
        "--grad-checkpoint",   # slower, but keeps memory low enough for a 16GB laptop
        "--val-batches", "2",
    ]
    start = time.time()
    result = subprocess.run(command, capture_output=True, text=True)
    seconds = time.time() - start
    if result.returncode != 0:
        raise SystemExit("Training failed:\n" + (result.stdout + result.stderr)[-2000:])

    match = re.search(r"PEAK_GB ([\d.]+)", result.stdout)
    if not match:
        raise SystemExit("Training finished but reported no peak memory:\n" + result.stdout[-1000:])
    return seconds, float(match.group(1)), iters


def test_student(args, adapter_dir, test_rows):
    """Run the student over the test set, one receipt at a time, the way it would run on a laptop."""
    import mlx.core as mx
    from mlx_lm import generate, load

    start = time.time()
    model, tokenizer = load(args.model, adapter_path=str(adapter_dir) if adapter_dir else None)[:2]
    load_seconds = time.time() - start

    mx.reset_peak_memory()
    per_example = []
    for row in test_rows:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": common.build_prompt(row["words"])}],
            add_generation_prompt=True, tokenize=False,
        )
        start = time.time()
        text = generate(model, tokenizer, prompt=prompt, max_tokens=300)
        seconds = time.time() - start
        per_example.append({
            "id": row["id"],
            "seconds": seconds,
            "out_tok": len(tokenizer.encode(text)),
            "scores": common.score_example(common.parse_json(text), row["gold"]),
        })
    return per_example, load_seconds, mx.get_peak_memory() / 1e9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("teacher", help="whose labels to learn from, e.g. anthropic/claude-sonnet-5.5")
    parser.add_argument("--n", type=int, required=True, help="how many teacher-labeled receipts to train on")
    parser.add_argument("--model", default=common.STUDENT_MODEL)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--limit", type=int, help="only test on the first N test receipts")
    args = parser.parse_args()

    run_name = f"student_{common.slug(args.teacher)}_n{args.n}"
    run_dir = common.DATA / run_name
    test_rows = common.load_split("test")[: args.limit]

    # 1. gather the teacher labels for the first N training receipts
    label_cost = label_seconds = 0.0
    n_used = 0
    usable, labels = [], {}
    if args.n > 0:
        cache_path = common.DATA / f"labels_{common.slug(args.teacher)}.jsonl"
        if not cache_path.exists():
            raise SystemExit(f"No labels yet. Run: python label.py {args.teacher} --n {args.n}")
        labels = {r["id"]: r for r in common.read_jsonl(cache_path)}
        wanted = common.load_split("train")[: args.n]
        missing = [r["id"] for r in wanted if r["id"] not in labels]
        if missing:
            raise SystemExit(f"{len(missing)} of the first {args.n} receipts aren't labeled. Run label.py with --n {args.n}")
        label_cost = sum(labels[r["id"]]["cost"] for r in wanted)
        label_seconds = sum(labels[r["id"]]["seconds"] for r in wanted)
        usable = [r for r in wanted if labels[r["id"]]["label"]]  # skip receipts where the teacher failed
        n_used = len(usable)

    # 2. train
    train_seconds = train_peak_gb = iters = 0
    if n_used > 0:
        write_training_files(run_dir, usable, common.load_split("valid"), labels)
        print(f"training on {n_used} receipts...")
        train_seconds, train_peak_gb, iters = train_student(args, run_dir, n_used)
        print(f"trained in {train_seconds:.0f}s, peak memory {train_peak_gb:.1f} GB")

    # 3. test
    print(f"testing on {len(test_rows)} receipts...")
    adapter_dir = run_dir / "adapters" if n_used > 0 else None
    per_example, load_seconds, infer_peak_gb = test_student(args, adapter_dir, test_rows)

    infer_seconds = sum(e["seconds"] for e in per_example)
    infer_tokens = sum(e["out_tok"] for e in per_example)
    summary = common.summarize([e["scores"] for e in per_example])
    common.print_summary(f"student trained on {n_used} teacher labels", summary)
    print(f"\n{infer_seconds / len(per_example):.1f}s per receipt, {infer_tokens / infer_seconds:.0f} tokens/s, inference peak memory {infer_peak_gb:.1f} GB")

    common.save_result(run_name, {
        "kind": "student",
        "student_model": args.model,
        "teacher": args.teacher,
        "n_train": args.n,
        "n_used": n_used,
        "epochs": args.epochs,
        "iters": iters,
        "label_cost": label_cost,
        "label_seconds_serial": label_seconds,
        "train_seconds": train_seconds,
        "train_peak_gb": train_peak_gb,
        "load_seconds": load_seconds,
        "infer_seconds": infer_seconds,
        "tokens_per_second": infer_tokens / infer_seconds,
        "infer_peak_gb": infer_peak_gb,
        "n_test": len(per_example),
        "summary": summary,
        "per_example": per_example,
    })


if __name__ == "__main__":
    main()
