"""Step 3: have the teacher label training receipts. This is the money we spend on distillation.

    python label.py anthropic/claude-sonnet-5.5 --n 500 --dry-run
    python label.py anthropic/claude-sonnet-5.5 --n 500

Labels are cached in data/labels_<teacher>.jsonl, so asking for a bigger N later
only pays for the receipts that aren't labeled yet. student.py reads this cache.
The teacher never sees the gold answers. Gold is only used to grade the teacher.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import common


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("teacher", help="OpenRouter model id")
    parser.add_argument("--n", type=int, required=True, help="label the first N training receipts")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    train = common.load_split("train")[: args.n]
    cache_path = common.DATA / f"labels_{common.slug(args.teacher)}.jsonl"
    cached = {r["id"]: r for r in common.read_jsonl(cache_path)} if cache_path.exists() else {}
    todo = [r for r in train if r["id"] not in cached]
    print(f"{len(train)} wanted, {len(cached)} already cached, {len(todo)} to label")

    if args.dry_run:
        common.dry_run_report(args.teacher, [common.build_prompt(r["words"]) for r in todo])
        return

    def label_one(row):
        reply = common.chat(args.teacher, common.build_prompt(row["words"]))
        label = common.parse_json(reply["text"])
        return {
            "id": row["id"],
            "label": label or None,  # None = teacher gave unusable output, student.py skips it
            "cost": reply["cost"],
            "seconds": reply["seconds"],
            "teacher_scores": common.score_example(label, row["gold"]),
        }

    try:
        with ThreadPoolExecutor(args.workers) as pool:
            for result in pool.map(label_one, todo):
                cached[result["id"]] = result
    finally:
        # save whatever finished, even if a call failed partway (out of credit, network, ...)
        order = [r["id"] for r in common.load_split("train")]  # keep the file in training order
        common.write_jsonl(cache_path, [cached[i] for i in order if i in cached])

    done = [cached[r["id"]] for r in train]
    total_cost = sum(r["cost"] for r in done)
    bad = sum(r["label"] is None for r in done)
    print(f"{len(done)} labels, {bad} unusable, total cost ${total_cost:.4f}")
    common.print_summary("teacher accuracy vs gold", common.summarize([r["teacher_scores"] for r in done]))


if __name__ == "__main__":
    main()
