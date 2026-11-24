"""Turn hand-written real messages (data/real_eval.txt) into data/real_eval.jsonl.

Each non-comment line of the .txt file is:
  message | type | party | item | qty | unit | amount
Use "-" for an empty (null) field. Lines starting with # are ignored. See data/REAL_EVAL.md.

Usage: python make_real_eval.py [--src data/real_eval.txt] [--out data/real_eval.jsonl]
"""

import argparse
import json
from pathlib import Path

TYPES = {"udhaar", "payment", "sale", "purchase", "expense"}
UNITS = {"kg", "litre", "packet", "dozen", "bori", "piece"}


def number(text):
    value = float(text.replace(",", ""))
    return int(value) if value.is_integer() else value


def parse_line(line):
    """'message | type | party | item | qty | unit | amount' -> (message, entry dict)."""
    parts = [p.strip() for p in line.rsplit("|", 6)]
    if len(parts) != 7:
        raise ValueError("expected 7 fields separated by |")
    msg, kind, party, item, qty, unit, amount = [None if p in ("-", "") else p for p in parts]
    if not msg:
        raise ValueError("empty message")
    if kind not in TYPES:
        raise ValueError(f"type must be one of {sorted(TYPES)}")
    if unit is not None and unit not in UNITS:
        raise ValueError(f"unit must be one of {sorted(UNITS)} or -")
    entry = {"type": kind, "party": party, "item": item,
             "qty": number(qty) if qty else None, "unit": unit,
             "amount": number(amount) if amount else None}
    return msg, entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/real_eval.txt")
    ap.add_argument("--out", default="data/real_eval.jsonl")
    ap.add_argument("--data", default="data", help="folder with train.jsonl/valid.jsonl for the leakage check")
    args = ap.parse_args()

    system = Path("system_prompt.txt").read_text(encoding="utf-8").strip()
    seen = set()
    for split in ("train", "valid"):
        path = Path(args.data) / f"{split}.jsonl"
        if path.exists():
            seen |= {json.loads(l)["messages"][1]["content"].lower()
                     for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}

    rows, errors = [], 0
    for n, line in enumerate(Path(args.src).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            msg, entry = parse_line(line)
        except ValueError as e:
            print(f"line {n}: {e}: {line}")
            errors += 1
            continue
        if msg.lower() in seen:
            print(f"line {n}: already in train/valid, skipped (eval must not leak): {msg}")
            errors += 1
            continue
        seen.add(msg.lower())
        rows.append({"messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": msg},
            {"role": "assistant", "content": json.dumps(entry, ensure_ascii=False)},
        ]})

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} examples -> {args.out}" + (f"  ({errors} lines skipped)" if errors else ""))


if __name__ == "__main__":
    main()
