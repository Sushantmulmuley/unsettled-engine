"""
Runs the AI labelling on YOUR computer. The Gemini key stays in an environment variable.

  1) Label about 1,000 reviews  ->  data/results.json
       python scripts/run_labelling.py --reviews splitwise_reviews_india.csv splitwise_reviews_more.csv

  2) Label the 30-review golden set and compare with your hand labels  ->  data/golden_eval_v2.json
       python scripts/run_labelling.py --golden
     (optional, for the evidence log: the older prompt)
       python scripts/run_labelling.py --golden --prompt scripts/prompt_v1.txt --tag v1

Needs:  set GEMINI_API_KEY=...   (Windows)   or   export GEMINI_API_KEY=...   (Mac/Linux)
Optional: GEMINI_MODEL (default gemini-flash-lite-latest)

Rules this script follows
- The AI only proposes. validate.py decides. A label that breaks the codebook, or whose quote is not
  word for word in the review, is rejected and counted. Nothing is silently repaired.
- One retry is allowed per review: the AI is told why its answer was rejected. Both attempts are counted.
- It can be stopped and started again. Finished reviews are saved in data/labels.jsonl and skipped.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from validate import validate, CB  # noqa: E402

DATA = os.path.join(ROOT, "data")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
BASE = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com")

CORE = re.compile(
    r"settle|\bowe[sd]?\b|pay\s?back|paid\s?back|repay|reimburs|balance|remind|simplif|debt|\bupi\b|"
    r"\bcash\b|paytm|gpay|google pay|phonepe|who paid|each person|share of", re.I)


# ----------------------------------------------------------------- data
def norm_text(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def load_reviews(paths):
    seen, rows = set(), []
    for p in paths:
        with open(p, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                text = (r.get("text") or "").replace("\r", " ").replace("\n", " ").strip()
                if not text:
                    text = (r.get("title") or "").strip()
                if not text:
                    continue
                key = norm_text(text)
                if key in seen:
                    continue
                seen.add(key)
                src = r.get("source", "")
                rows.append({
                    "source": src,
                    "app": "settleup" if "settleup" in src else "splitwise",
                    "date": r.get("date", ""),
                    "rating": int(r["rating"]) if str(r.get("rating", "")).isdigit() else None,
                    "text": text,
                })
    return rows


def load_extra(path):
    """Public blog / forum passages: JSON list of {source, text}. They are always labelled, never sampled out."""
    out = []
    for d in json.load(open(path, encoding="utf-8")):
        out.append({"source": d["source"], "app": "other", "date": d.get("date", ""), "rating": None,
                    "text": " ".join(d["text"].split()), "extra": True})
    return out


def build_sample(rows, n_relevant, n_random, seed):
    rng = random.Random(seed)
    for r in rows:
        r["keyword_hit"] = bool(CORE.search(r["text"])) and len(r["text"].split()) >= 8
    hits = [r for r in rows if r["keyword_hit"]]
    rng.shuffle(hits)
    chosen_hits = hits[:n_relevant]
    pool = list(rows)
    rng.shuffle(pool)
    rand = pool[:n_random]
    for r in rows:
        r["in_random"] = False
    for r in rand:
        r["in_random"] = True
    keep, ids = [], set()
    for r in chosen_hits + rand:
        if id(r) not in ids:
            ids.add(id(r))
            keep.append(r)
    for i, r in enumerate(keep, 1):
        r["id"] = f"R{i:04d}"
    return keep, {"unique_reviews": len(rows), "keyword_hits_available": len(hits),
                  "keyword_hits_used": len(chosen_hits), "random_used": len(rand), "seed": seed}


NEW = ['group_size', 'amount_band', 'expectation_after_adding', 'said_outside_app', 'who_is_slow']

# ----------------------------------------------------------------- Gemini
def schema():
    f = CB
    en = lambda vals: {"type": "STRING", "enum": vals}
    return {
        "type": "OBJECT",
        "properties": {
            "relevance_to_metric": en(f["relevance_to_metric"]),
            "journey_stage": en(f["journey_stage"]),
            "themes": {"type": "ARRAY", "items": en(f["themes"]), "maxItems": 3},
            "group_type": en(f["group_type"]),
            "mentions_delay": en(f["mentions_delay"]),
            "mentions_paid_outside_app": en(f["mentions_paid_outside_app"]),
            "who_speaks": en(f["who_speaks"]),
            "unmet_need_text": {"type": "STRING"},
            "quote": {"type": "STRING"},
            "confidence": en(f["confidence"]),
            **{k: en(f[k]) for k in NEW},
        },
        "required": ["relevance_to_metric", "journey_stage", "themes", "group_type", "mentions_delay",
                     "mentions_paid_outside_app", "who_speaks", "unmet_need_text", "quote", "confidence"] + NEW,
    }


SCHEMA = schema()
_lock = threading.Lock()


def call_gemini(system_prompt, user_text, key):
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                             "responseSchema": SCHEMA},
    }
    url = f"{BASE}/v1beta/models/{MODEL}:generateContent"
    data = json.dumps(body).encode("utf-8")
    last = "no answer"
    for attempt in range(6):
        req = urllib.request.Request(url, data=data, method="POST", headers={
            "Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            text = out["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")[:220]
            except Exception:
                msg = ""
            last = f"HTTP {e.code} {msg}".strip()
            if e.code in (429, 500, 503):
                time.sleep(min(60, 4 * (attempt + 1) ** 2))
                continue
            raise RuntimeError(last)  # never print the key or the URL
        except (KeyError, IndexError, json.JSONDecodeError):
            return {"_unparseable": True}
        except Exception as e:
            last = type(e).__name__
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Gemini did not answer after several tries. Last reason: {last}")


def label_one(text, system_prompt, key, mock=False):
    """Returns (label_or_None, rejected_reasons_or_None, attempts, first_try_ok)."""
    prompt_text = f"Text to label:\n\"\"\"\n{text}\n\"\"\""
    first_ok = None
    reasons = None
    label = None
    for attempt in (1, 2):
        extra = ""
        if attempt == 2:
            extra = ("\n\nYour previous answer was rejected by the checker: "
                     + ", ".join(reasons) + ". Answer again. The quote must be copied word for word from the text.")
        label = mock_label(text) if mock else call_gemini(system_prompt, prompt_text + extra, key)
        ok, reasons = validate(label, text)
        if attempt == 1:
            first_ok = ok
        if ok:
            return label, None, attempt, first_ok
    return None, reasons, 2, first_ok


def mock_label(text):
    """Keyword stand-in used ONLY to test the pipeline and page. Never used for real results."""
    t = text.lower()
    rel = "direct" if re.search(r"settle|owe|pay back|balance|remind", t) else ("indirect" if re.search(r"group|add|contact", t) else "none")
    themes = []
    if rel != "none":
        if "remind" in t: themes.append("reminders_feature")
        if re.search(r"limit|pro\b|premium|paywall", t): themes.append("pricing_or_limits")
        if re.search(r"balance|wrong|owe", t): themes.append("balance_trust_or_doubt")
        if not themes: themes.append("other")
    words = text.split()
    return {"relevance_to_metric": rel, "journey_stage": "settling" if rel == "direct" else "not_about_the_journey",
            "themes": themes[:3], "group_type": "trip" if "trip" in t else "unclear", "mentions_delay": "unclear",
            "mentions_paid_outside_app": "yes" if re.search(r"upi|cash", t) else "unclear", "who_speaks": "unclear",
            "unmet_need_text": "", "quote": " ".join(words[:8]) if rel != "none" else "", "confidence": "low",
            "group_size": "unclear", "amount_band": "unclear", "expectation_after_adding": "not_stated",
            "said_outside_app": "unclear", "who_is_slow": "not_stated"}


# ----------------------------------------------------------------- jobs
def run_sample(args, key, system_prompt):
    rows = load_reviews(args.reviews)
    sample, info = build_sample(rows, args.n_relevant, args.n_random, args.seed)
    if args.extra:
        ex = load_extra(args.extra)
        for i, e in enumerate(ex, 1):
            e.update({"id": f"X{i:03d}", "keyword_hit": True, "in_random": False})
        sample += ex
        info["extra_passages"] = len(ex)
    print(f"{info['unique_reviews']} unique reviews; labelling {len(sample)} "
          f"({info['keyword_hits_used']} settling-related + {info['random_used']} random)")
    path = os.path.join(DATA, "labels.mock.jsonl" if args.mock else "labels.jsonl")
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                done[d["text_key"]] = d
    todo = [r for r in sample if norm_text(r["text"]) not in done]
    print(f"{len(sample) - len(todo)} already done, {len(todo)} to go")
    counter = {"n": 0}

    fails = {"n": 0, "streak": 0}

    def work(r):
        if fails["streak"] >= 12:
            return  # too many failures in a row (quota or network): stop sending, keep what is saved
        try:
            label, rej, attempts, first_ok = label_one(r["text"], system_prompt, key, args.mock)
        except Exception as e:
            with _lock:
                fails["n"] += 1
                fails["streak"] += 1
                print(f"  skipped one review ({e}). It will be retried next run.")
            time.sleep(10)
            return
        fails["streak"] = 0
        rec = {"text_key": norm_text(r["text"]), "label": label, "rejected": rej, "attempts": attempts,
               "first_try_ok": first_ok}
        with _lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[rec["text_key"]] = rec
            counter["n"] += 1
            if counter["n"] % 25 == 0:
                print(f"  {counter['n']}/{len(todo)} done")
        if args.sleep:
            time.sleep(args.sleep)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))
    if fails["n"]:
        print(f"{fails['n']} review(s) were skipped. Run the same command again to finish them.")
        if fails["streak"] >= 12:
            print("Stopped early: Gemini kept refusing. Read the reason printed above. Your finished work is saved.")

    items = []
    for r in sample:
        d = done.get(norm_text(r["text"]))
        if not d:
            continue
        items.append({"id": r["id"], "source": r["source"], "app": r["app"], "date": r["date"],
                      "rating": r["rating"], "keyword_hit": r["keyword_hit"], "in_random": r["in_random"],
                      "text": r["text"][:600], "label": d["label"], "rejected": d["rejected"],
                      "attempts": d["attempts"]})
    first_ok = sum(1 for r in sample if (done.get(norm_text(r["text"])) or {}).get("first_try_ok"))
    final_ok = sum(1 for i in items if i["label"])
    meta = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": "mock (test only)" if args.mock else MODEL,
            "prompt_sha": hashlib.sha256(system_prompt.encode()).hexdigest()[:10],
            "codebook_version": json.load(open(os.path.join(DATA, "codebook.json")))["version"],
            "sampling": info, "labelled": len(items), "first_try_valid": first_ok,
            "final_valid": final_ok, "rejected_after_retry": len(items) - final_ok}
    out = os.path.join(DATA, "results.mock.json" if args.mock else "results.json")
    json.dump({"meta": meta, "items": items}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"Saved {out}: {final_ok} valid, {len(items) - final_ok} rejected after retry, "
          f"{first_ok} valid on first try")


def run_golden(args, key, system_prompt):
    gold = json.load(open(os.path.join(ROOT, "golden", "golden_set.json"), encoding="utf-8"))
    rows = []
    for g in gold:
        label, rej, attempts, first_ok = label_one(g["text"], system_prompt, key, args.mock)
        rows.append({"id": g["id"], "stars": g["stars"], "text": g["text"], "human": g["human"],
                     "ai": label, "rejected": rej, "attempts": attempts, "first_try_ok": first_ok})
        if args.sleep:
            time.sleep(args.sleep)
        print(f"  {g['id']} done")
    n = len(rows)
    scored = [r for r in rows if r["ai"]]
    rel_exact = sum(r["ai"]["relevance_to_metric"] == r["human"]["relevance"] for r in scored)
    rel_bin = sum((r["ai"]["relevance_to_metric"] != "none") == (r["human"]["relevance"] != "none") for r in scored)
    th = [r for r in scored if r["human"]["theme"]]
    th_any = sum(r["human"]["theme"] in r["ai"]["themes"] for r in th)
    th_top = sum(bool(r["ai"]["themes"]) and r["ai"]["themes"][0] == r["human"]["theme"] for r in th)
    gt = [r for r in scored if r["human"]["theme"] and r["human"]["group_type"]]
    gt_ok = sum(r["ai"]["group_type"] == r["human"]["group_type"] for r in gt)
    disagreements = [{"id": r["id"], "text": r["text"][:300], "human": r["human"], "ai": r["ai"]}
                     for r in scored if r["ai"]["relevance_to_metric"] != r["human"]["relevance"]]
    summary = {"items": n, "ai_labels_valid": len(scored),
               "relevance_exact": [rel_exact, len(scored)], "relevant_vs_none": [rel_bin, len(scored)],
               "theme_in_ai_themes": [th_any, len(th)], "theme_is_ai_top": [th_top, len(th)],
               "group_type_exact": [gt_ok, len(gt)],
               "first_try_valid": sum(1 for r in rows if r["first_try_ok"])}
    out = {"tag": args.tag, "model": "mock (test only)" if args.mock else MODEL,
           "prompt_sha": hashlib.sha256(system_prompt.encode()).hexdigest()[:10],
           "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "summary": summary, "disagreements": disagreements, "rows": rows}
    path = os.path.join(DATA, f"golden_eval_{args.tag}{'.mock' if args.mock else ''}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Saved", path)
    for k, v in summary.items():
        print(f"  {k}: {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", nargs="+", help="review CSV files")
    ap.add_argument("--extra", help="JSON file of blog/forum passages (data/extra_sources.json)")
    ap.add_argument("--golden", action="store_true", help="label the golden set instead")
    ap.add_argument("--prompt", default=os.path.join(HERE, "prompt_system.txt"))
    ap.add_argument("--tag", default="v2", help="name for the golden run, e.g. v1 or v2")
    ap.add_argument("--n-relevant", type=int, default=700)
    ap.add_argument("--n-random", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds to wait after each call")
    ap.add_argument("--mock", action="store_true", help="TEST ONLY: no AI, keyword stand-in")
    args = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key and not args.mock:
        sys.exit("GEMINI_API_KEY is not set. Set it as an environment variable first (never paste it into a file).")
    system_prompt = open(args.prompt, encoding="utf-8").read()
    if args.golden:
        run_golden(args, key, system_prompt)
    else:
        if not args.reviews:
            sys.exit("Give the review files:  --reviews splitwise_reviews_india.csv splitwise_reviews_more.csv")
        run_sample(args, key, system_prompt)


if __name__ == "__main__":
    main()
