"""Compare the base and fine-tuned models on eval.jsonl (held-out examples) through Ollama.

Usage:
  ollama pull qwen3:1.7b                      # base model
  ollama create munshi -f Modelfile           # your fine-tuned GGUF
  python evaluate.py --eval data/eval.jsonl --models qwen3:1.7b munshi
  python evaluate.py --eval data/eval.jsonl data/real_eval.jsonl --models qwen3:1.7b munshi

Prints exact-match and per-field accuracy for each model on each eval file
(reported separately; empty files are skipped), and writes
results_<model>_<evalfile>.jsonl so you can pick before/after examples for the write-up.
"""

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

FIELDS = ["type", "party", "item", "qty", "unit", "amount"]


def ask(model, messages, host):
    body = json.dumps({
        "model": model, "messages": messages, "stream": False, "format": "json",
        "think": False, "options": {"temperature": 0},
    }).encode()
    req = urllib.request.Request(f"{host}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["message"]["content"]


def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def norm(v):
    if isinstance(v, str):
        v = v.strip().lower()
        try:
            return float(v.replace(",", ""))
        except ValueError:
            return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return v


def evaluate(model, eval_path, rows, host):
    exact, valid_json, field_ok, latency = 0, 0, {f: 0 for f in FIELDS}, 0.0
    tag = f"{model.replace(':', '_').replace('/', '_')}_{Path(eval_path).stem}"
    with open(f"results_{tag}.jsonl", "w", encoding="utf-8") as out:
        for r in rows:
            prompt, gold = r["messages"][:2], json.loads(r["messages"][2]["content"])
            t0 = time.time()
            raw = ask(model, prompt, host)
            latency += time.time() - t0
            pred = parse(raw)
            ok = {f: pred is not None and norm(pred.get(f)) == norm(gold[f]) for f in FIELDS}
            valid_json += pred is not None
            exact += all(ok.values())
            for f in FIELDS:
                field_ok[f] += ok[f]
            out.write(json.dumps({"input": prompt[1]["content"], "gold": gold, "output": raw,
                                  "exact": all(ok.values())}, ensure_ascii=False) + "\n")
    n = len(rows)
    print(f"\n== {model} on {eval_path} ({n} held-out examples) ==")
    print(f"exact match: {exact}/{n} ({exact / n:.0%})   valid JSON: {valid_json}/{n}   "
          f"avg latency: {latency / n:.2f}s")
    print("per field:  " + "  ".join(f"{f} {field_ok[f] / n:.0%}" for f in FIELDS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="+", default=["data/eval.jsonl"],
                    help="one or more eval files; each is reported separately")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    evals = []
    for path in args.eval:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        if args.limit:
            rows = rows[: args.limit]
        if not rows:
            print(f"(skipping {path}: no examples yet)")
            continue
        evals.append((path, rows))

    for model in args.models:
        for path, rows in evals:
            evaluate(model, path, rows, args.host)


if __name__ == "__main__":
    main()
