"""Step 1: download SROIE receipts and split them. Free, no API key needed.

    python prepare.py

Writes data/train.jsonl, data/valid.jsonl, data/test.jsonl.
Each row: {"id", "words": [OCR lines], "gold": {company, date, address, total}}
"""
import json
import time
import urllib.parse
import urllib.request

from common import DATA, FIELDS, write_jsonl

DATASET = "jsdnrs/ICDAR2019-SROIE"
VALID_SIZE = 100  # last 100 training receipts are held back, so training pool = 526


def fetch_split(split):
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode(
            {"dataset": DATASET, "config": "default", "split": split, "offset": offset, "length": 100}
        )
        for attempt in range(5):
            try:
                url = f"https://datasets-server.huggingface.co/rows?{query}"
                with urllib.request.urlopen(url, timeout=60) as response:
                    page = json.load(response)
                break
            except Exception:
                time.sleep(2 ** attempt)  # the server rate-limits, so back off and retry
        else:
            raise SystemExit(f"Could not download {split} at offset {offset}")

        for item in page["rows"]:
            r = item["row"]
            rows.append({
                "id": r["key"],
                "words": r["words"],
                "gold": {f: r["entities"].get(f, "") for f in FIELDS},
            })
        offset += 100
        if offset >= page["num_rows_total"]:
            return rows


if __name__ == "__main__":
    train_all = fetch_split("train")
    test = fetch_split("test")
    train, valid = train_all[:-VALID_SIZE], train_all[-VALID_SIZE:]

    write_jsonl(DATA / "train.jsonl", train)
    write_jsonl(DATA / "valid.jsonl", valid)
    write_jsonl(DATA / "test.jsonl", test)

    lengths = sorted(len("\n".join(r["words"])) // 4 for r in train)  # rough token counts
    print(f"train {len(train)}, valid {len(valid)}, test {len(test)}")
    print(f"receipt length in tokens (approx): median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
