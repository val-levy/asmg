"""Step 2: run an API model over the test set. This is what we're trying to beat on cost.

    python baseline.py anthropic/claude-haiku-5.5 --dry-run     # estimate cost, call nothing
    python baseline.py anthropic/claude-haiku-5.5 --limit 20    # small pilot
    python baseline.py anthropic/claude-haiku-5.5               # full test set
    python baseline.py anthropic/claude-haiku-5.5 --no-reasoning  # same, with Haiku's thinking turned off

Saves results/baseline_<model>.json with accuracy, dollars, and time per receipt.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import common


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="OpenRouter model id, e.g. anthropic/claude-sonnet-5.5")
    parser.add_argument("--limit", type=int, help="only use the first N test receipts")
    parser.add_argument("--workers", type=int, default=8, help="how many calls run at once")
    parser.add_argument("--no-reasoning", action="store_true", help="turn off the model's thinking step (Haiku 5.5 thinks by default)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = common.load_split("test")[: args.limit]
    prompts = [common.build_prompt(r["words"]) for r in rows]
    if args.dry_run:
        common.dry_run_report(args.model, prompts)
        return

    def run_one(row):
        reply = common.chat(args.model, common.build_prompt(row["words"]), reasoning=not args.no_reasoning)
        pred = common.parse_json(reply["text"])
        return {
            "id": row["id"],
            "cost": reply["cost"],
            "seconds": reply["seconds"],
            "in_tok": reply["in_tok"],
            "out_tok": reply["out_tok"],
            "pred": pred,  # kept so we can look at the misses
            "scores": common.score_example(pred, row["gold"]),
        }

    start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        per_example = list(pool.map(run_one, rows))
    wall_seconds = time.time() - start

    name = args.model + (" (no reasoning)" if args.no_reasoning else "")
    summary = common.summarize([e["scores"] for e in per_example])
    total_cost = sum(e["cost"] for e in per_example)
    common.print_summary(f"{name} on {len(rows)} receipts", summary)
    print(f"\ncost ${total_cost:.4f} (${total_cost / len(rows):.5f} per receipt), wall time {wall_seconds:.0f}s with {args.workers} workers")

    common.save_result(f"baseline_{common.slug(name)}".replace(" ", "_"), {
        "kind": "api",
        "model": name,
        "n_test": len(rows),
        "workers": args.workers,
        "wall_seconds": wall_seconds,
        "total_cost": total_cost,
        "summary": summary,
        "per_example": per_example,
    })


if __name__ == "__main__":
    main()
