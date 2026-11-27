"""Turn hand-written real messages (data/real_eval.txt) into data/real_eval.jsonl.

Two layouts are accepted, and can be mixed:
  message | type | party | item | qty | unit | amount      (one line, "-" for an empty field)
or a message line followed by its JSON entry on the next line:
  message
    -> {"type": ..., "party": ..., "item": ..., "qty": ..., "unit": ..., "amount": ...}
Lines starting with # are ignored. See data/REAL_EVAL.md.

Usage: python make_real_eval.py [--src data/real_eval.txt] [--out data/real_eval.jsonl]
"""

import argparse
import json
from pathlib import Path

TYPES = {"udhaar", "payment", "sale", "purchase", "expense"}
UNITS = {"kg", "litre", "packet", "dozen", "bori", "piece"}
FIELDS = ["type", "party", "item", "qty", "unit", "amount"]


def number(text):
    value = float(text.replace(",", ""))
    return int(value) if value.is_integer() else value


def check(msg, entry):
    """Raise ValueError unless entry is a valid ledger entry for a non-empty message."""
    if not msg:
        raise ValueError("empty message")
    if entry["type"] not in TYPES:
        raise ValueError(f"type must be one of {sorted(TYPES)}")
    if entry["unit"] is not None and entry["unit"] not in UNITS:
        raise ValueError(f"unit must be one of {sorted(UNITS)} or null")
    for key in ("qty", "amount"):
        if entry[key] is not None and (isinstance(entry[key], bool) or not isinstance(entry[key], (int, float))):
            raise ValueError(f"{key} must be a number or null")
    return msg, entry


def parse_line(line):
    """'message | type | party | item | qty | unit | amount' -> (message, entry dict)."""
    parts = [p.strip() for p in line.rsplit("|", 6)]
    if len(parts) != 7:
        raise ValueError("expected 7 fields separated by |")
    msg, kind, party, item, qty, unit, amount = [None if p in ("-", "") else p for p in parts]
    entry = {"type": kind, "party": party, "item": item,
             "qty": number(qty) if qty else None, "unit": unit,
             "amount": number(amount) if amount else None}
    return check(msg, entry)


def parse_arrow(msg, line):
    """A message plus its '-> {json}' line -> (message, entry dict)."""
    try:
        entry = json.loads(line.strip()[2:])
    except json.JSONDecodeError as e:
        raise ValueError(f"bad JSON after ->: {e}") from None
    if not isinstance(entry, dict) or sorted(entry) != sorted(FIELDS):
        raise ValueError(f"JSON must have exactly the keys {FIELDS}")
    return check(msg.strip(), {k: entry[k] for k in FIELDS})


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

    rows, errors, pending = [], 0, None  # pending: (line number, message) waiting for its -> line
    for n, line in enumerate(Path(args.src).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        is_arrow = line.lstrip().startswith("->")
        if pending and not is_arrow:
            print(f"line {pending[0]}: message has no '-> {{json}}' line after it: {pending[1]}")
            errors += 1
            pending = None
        try:
            if is_arrow:
                if not pending:
                    raise ValueError("'->' line without a message line before it")
                msg, entry = parse_arrow(pending[1], line)
                pending = None
            elif "|" in line:
                msg, entry = parse_line(line)
            else:
                pending = (n, line)
                continue
        except ValueError as e:
            print(f"line {n}: {e}: {line}")
            errors += 1
            pending = None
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
    if pending:
        print(f"line {pending[0]}: message has no '-> {{json}}' line after it: {pending[1]}")
        errors += 1

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} examples -> {args.out}" + (f"  ({errors} lines skipped)" if errors else ""))


if __name__ == "__main__":
    main()
