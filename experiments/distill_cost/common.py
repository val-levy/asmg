"""Shared pieces for the distill-cost experiment.

Everything the scripts have in common lives here:
  - where files go
  - the prompt every model sees (student, Haiku, Sonnet all get the same one)
  - the OpenRouter client (stdlib only)
  - scoring against gold labels
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"        # downloaded SROIE + cached teacher labels
RESULTS = HERE / "results"  # one json file per run, read by report.py

FIELDS = ["company", "date", "address", "total"]
FUZZY_FIELDS = ["company", "address"]  # noisy OCR text: scored by similarity
THRESHOLDS = [1.0, 0.9, 0.8]           # a fuzzy field is "correct" if similarity >= threshold
HEADLINE = 0.9                         # the threshold we quote when we need just one number

STUDENT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def load_env():
    """Read KEY=value lines from the repo-root or experiments/ env file into the environment.
    A variable already set in your shell wins."""
    for path in (HERE.parent.parent / ".env", HERE.parent / ".env"):
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            line = line.strip().removeprefix("export ")
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


load_env()


# ---------- small file helpers ----------

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_result(name, obj):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2))
    print(f"saved {path}")


def load_split(name):
    """name is train, valid or test. Rows look like {id, words, gold}."""
    return read_jsonl(DATA / f"{name}.jsonl")


def slug(model):
    """anthropic/claude-haiku-5.5 -> anthropic_claude-haiku-5.5 (safe in a filename)"""
    return model.replace("/", "_")


# ---------- the prompt ----------

def build_prompt(words):
    text = "\n".join(words)
    return (
        "Extract these fields from the receipt below: company, date, address, total.\n"
        'Reply with only JSON like {"company": "...", "date": "...", "address": "...", "total": "..."}\n\n'
        f"Receipt:\n{text}"
    )


def parse_json(text):
    """Pull the first {...} out of a model reply. Returns {} if there isn't a valid one."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {}
    try:
        result = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return result if isinstance(result, dict) else {}


# ---------- OpenRouter ----------

API_URL = "https://openrouter.ai/api/v1/chat/completions"


def chat(model, prompt, max_tokens=1500, reasoning=True):
    """One OpenRouter call. Returns text, dollars spent, token counts, and seconds taken.

    Some models (Haiku 5.5) think before answering by default, which costs tokens, time and money.
    reasoning=False turns that off. Not every model accepts that (Sonnet 5.5 rejects it), so it's opt-in.
    """
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY in experiments/.env or your shell.")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "usage": {"include": True},  # asks OpenRouter to report the real cost
        **({} if reasoning else {"reasoning": {"enabled": False}}),
    }).encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def post_once():
        start = time.time()
        request = urllib.request.Request(API_URL, body, headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response), time.time() - start

    for attempt in range(5):
        try:
            data, seconds = post_once()
            break
        except OSError as error:  # covers HTTP errors, dropped connections and timeouts
            if isinstance(error, urllib.error.HTTPError) and error.code not in (429, 500, 502, 503):
                raise  # a real client error (bad request, bad key): retrying won't help
            time.sleep(2 ** attempt)  # rate limited, server hiccup or network blip: wait, then retry
    else:
        data, seconds = post_once()  # last try: any error goes through

    usage = data.get("usage", {})
    in_tok = usage.get("prompt_tokens", 0)
    out_tok = usage.get("completion_tokens", 0)
    cost = usage.get("cost")
    if cost is None:  # OpenRouter didn't report it, so work it out from the price list
        price_in, price_out = prices(model)
        cost = in_tok * price_in + out_tok * price_out
    return {
        "text": data["choices"][0]["message"]["content"] or "",
        "cost": cost,
        "in_tok": in_tok,
        "out_tok": out_tok,
        "seconds": seconds,
    }


@lru_cache(maxsize=None)
def prices(model):
    """(dollars per input token, dollars per output token). The price list is public, no key needed."""
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=30) as response:
        models = json.load(response)["data"]
    for m in models:
        if m["id"] == model:
            return float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])
    raise SystemExit(f"Model {model!r} not found on OpenRouter.")


def dry_run_report(model, prompts, out_tokens_each=80):
    """Print what a run would cost without calling the API. Tokens are estimated as chars / 4."""
    price_in, price_out = prices(model)
    in_tok = sum(len(p) for p in prompts) // 4
    out_tok = out_tokens_each * len(prompts)
    cost = in_tok * price_in + out_tok * price_out
    print(f"[dry run] {model}: {len(prompts)} calls, ~{in_tok:,} input tokens, ~{out_tok:,} output tokens")
    print(f"[dry run] estimated cost: ${cost:.4f}   (no API calls made)")


# ---------- scoring ----------

DATE_FORMATS = [
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d", "%Y/%m/%d",
    "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
    "%d %b %Y", "%d-%b-%Y", "%d %B %Y", "%d %b %y", "%d-%b-%y", "%b %d %Y", "%b %d, %Y",
]


def norm_text(s):
    """lowercase, drop punctuation, collapse spaces: 'BOOK TA .K (TAMAN)' -> 'book ta k taman'"""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(s).lower()).split())


def similarity(a, b):
    """0.0 (nothing alike) to 1.0 (identical once normalized)"""
    return SequenceMatcher(None, norm_text(a), norm_text(b)).ratio()


def norm_date(s):
    """Turn any date we recognise into YYYY-MM-DD so '25/12/2018' and '25 Dec 2018' match."""
    s = str(s).strip()
    s = re.sub(r"[\sT]+\d{1,2}:\d{2}(:\d{2})?\s*(am|pm)?$", "", s, flags=re.I)  # drop a trailing time
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    return s.lower()  # unknown format: compare as plain text


def norm_total(s):
    """'RM 1,234.50' -> '1234.50'"""
    cleaned = re.sub(r"[^0-9.]", "", str(s))
    try:
        return f"{float(cleaned):.2f}"
    except ValueError:
        return str(s).strip().lower()


def score_example(pred, gold):
    """Score one prediction. company/address are similarity 0..1. date/total are 1 or 0."""
    get = lambda d, k: str(d.get(k) or "")
    return {
        "company": similarity(get(pred, "company"), get(gold, "company")),
        "address": similarity(get(pred, "address"), get(gold, "address")),
        "date": float(norm_date(get(pred, "date")) == norm_date(get(gold, "date"))),
        "total": float(norm_total(get(pred, "total")) == norm_total(get(gold, "total"))),
    }


def summarize(all_scores):
    """Accuracy per field and overall, at each fuzzy threshold. Returns {'at_0.9': {'company': ..., 'mean': ...}}."""
    out = {}
    for t in THRESHOLDS:
        per_field = {}
        for f in FIELDS:
            if f in FUZZY_FIELDS:
                hits = [s[f] >= t for s in all_scores]
            else:
                hits = [s[f] == 1.0 for s in all_scores]
            per_field[f] = sum(hits) / len(hits) if hits else 0.0
        per_field["mean"] = sum(per_field[f] for f in FIELDS) / len(FIELDS)
        out[f"at_{t}"] = per_field
    return out


def print_summary(title, summary):
    print(f"\n{title}")
    print(f"  {'threshold':<10}" + "".join(f"{f:>10}" for f in FIELDS) + f"{'mean':>10}")
    for key, row in summary.items():
        print(f"  {key[3:]:<10}" + "".join(f"{row[f]:>10.1%}" for f in FIELDS) + f"{row['mean']:>10.1%}")
