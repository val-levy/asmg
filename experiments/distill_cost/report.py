"""Step 5: turn everything in results/ into plain tables.

    python report.py
    python report.py --workers 8 --redistill-every 5000

--workers          how many API calls you'd run in parallel (decides the API's time per receipt)
--redistill-every  pay the distillation cost again every K receipts (the "nodes drift" case)
"""
import argparse
import json
import math

import common

VOLUMES = [1_000, 10_000, 100_000]


def money(x):
    return f"${x:,.2f}" if x >= 0.01 else f"${x:.4f}"


def duration(seconds):
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    if seconds < 172800:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


def load_results():
    results = [json.loads(p.read_text()) for p in sorted(common.RESULTS.glob("*.json"))]
    apis = [r for r in results if r["kind"] == "api"]
    students = sorted((r for r in results if r["kind"] == "student"), key=lambda r: (r["teacher"], r["n_train"]))
    return apis, students


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--redistill-every", type=int, default=0)
    args = parser.parse_args()
    apis, students = load_results()
    if not apis and not students:
        raise SystemExit("results/ is empty. Run baseline.py and student.py first.")

    # Put every method on the same footing: a fixed cost, plus a cost for each receipt.
    methods = []
    for r in apis:
        n = r["n_test"]
        methods.append({
            "name": r["model"], "summary": r["summary"],
            "fixed_cost": 0.0, "fixed_seconds": 0.0,
            "cost_per_task": r["total_cost"] / n,
            "seconds_per_task": sum(e["seconds"] for e in r["per_example"]) / n / args.workers,
        })
    for r in students:
        methods.append({
            "name": f"student n={r['n_train']} (teacher {r['teacher'].split('/')[-1]})", "summary": r["summary"],
            "fixed_cost": r["label_cost"],
            "fixed_seconds": r["label_seconds_serial"] / args.workers + r["train_seconds"],
            "cost_per_task": 0.0,  # runs on your own machine (electricity not counted)
            "seconds_per_task": r["infer_seconds"] / r["n_test"],
        })

    # 1. quality
    head = f"at_{common.HEADLINE}"
    print(f"\n== 1. ACCURACY  (company/address count as right at similarity >= {common.HEADLINE}) ==")
    print(f"{'method':<46}" + "".join(f"{f:>9}" for f in common.FIELDS) + f"{'mean@.9':>9}{'mean@1':>8}{'mean@.8':>9}")
    for m in methods:
        s = m["summary"]
        print(f"{m['name']:<46}" + "".join(f"{s[head][f]:>9.1%}" for f in common.FIELDS)
              + f"{s[head]['mean']:>9.1%}{s['at_1.0']['mean']:>8.1%}{s['at_0.8']['mean']:>9.1%}")

    # 2. what each method costs before and after it is set up
    print(f"\n== 2. COST STRUCTURE  (API time assumes {args.workers} calls in parallel) ==")
    print(f"{'method':<46}{'fixed $':>10}{'fixed time':>12}{'$ / receipt':>13}{'time / receipt':>16}")
    for m in methods:
        print(f"{m['name']:<46}{money(m['fixed_cost']):>10}{duration(m['fixed_seconds']):>12}"
              f"{money(m['cost_per_task']):>13}{m['seconds_per_task']:>15.2f}s")

    # 3. how total cost grows with volume
    redo = args.redistill_every
    note = f", re-distilling every {redo:,} receipts" if redo else ""
    print(f"\n== 3. TOTAL COST BY VOLUME{note} ==")
    print(f"{'method':<46}" + "".join(f"{v:>10,} $ {v:>8,} time" for v in VOLUMES))
    for m in methods:
        cells = ""
        for v in VOLUMES:
            setups = math.ceil(v / redo) if redo and m["fixed_cost"] else 1
            cells += f"{money(setups * m['fixed_cost'] + v * m['cost_per_task']):>13}"
            cells += f"{duration(setups * m['fixed_seconds'] + v * m['seconds_per_task']):>14}"
        print(f"{m['name']:<46}{cells}")

    # 4. when does the student catch up?
    print("\n== 4. BREAK-EVEN: receipts needed before the student is cheaper than each API model ==")
    print("(only meaningful if the student's accuracy in section 1 is close to the API model's)")
    for s in (m for m in methods if m["fixed_cost"]):
        for a in (m for m in methods if m["cost_per_task"] and not m["fixed_cost"]):
            dollars = f"{s['fixed_cost'] / a['cost_per_task']:,.0f}"
            time_gap = a["seconds_per_task"] - s["seconds_per_task"]
            when = f"{s['fixed_seconds'] / time_gap:,.0f}" if time_gap > 0 else "never, student is slower per receipt"
            print(f"  {s['name']:<46} vs {a['name']:<28} dollars: {dollars:>9}   time: {when}")


if __name__ == "__main__":
    main()
