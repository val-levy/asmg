# Distill-cost experiment

Question: is a distilled small model ever cheaper than paying an API, at comparable quality?
And do both costs grow linearly with volume?

Task: pull company, date, address, total out of messy OCR'd receipts (SROIE).
Contenders: the API models (via OpenRouter) vs a 1.5B student trained on teacher labels.

Run from this folder with the project's venv python:

```bash
cd experiments/distill_cost
# put OPENROUTER_API_KEY=... in experiments/.env (git-ignored), or export it in your shell

../../.venv/bin/python prepare.py                                   # 1. download data (free)

../../.venv/bin/python baseline.py anthropic/claude-haiku-5.5 --dry-run    # see the estimated cost first
../../.venv/bin/python baseline.py anthropic/claude-haiku-5.5 --limit 20   # small pilot
../../.venv/bin/python baseline.py anthropic/claude-haiku-5.5              # 2. API baselines
../../.venv/bin/python baseline.py anthropic/claude-sonnet-5.5

../../.venv/bin/python label.py anthropic/claude-sonnet-5.5 --n 500 --dry-run
../../.venv/bin/python label.py anthropic/claude-sonnet-5.5 --n 500        # 3. teacher labels (the $ cost)

for n in 0 50 100 200 500; do                                       # 4. train + test students
  ../../.venv/bin/python student.py anthropic/claude-sonnet-5.5 --n $n
done

../../.venv/bin/python report.py                                    # 5. tables
```

Notes:

- The student learns only from teacher labels. Gold labels are used for grading (and for a 10-receipt validation-loss printout).
- Student cost is the teacher's API spend plus local training time. Electricity is not counted.
- Scale numbers in the report are projected from the measured per-receipt cost and time, not run at 100k.
- `data/` and `results/` are git-ignored.
