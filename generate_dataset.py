"""Generate a synthetic Roman-Urdu shop-ledger dataset for the finetune-anywhere json-extractor recipe.

Each example: a shopkeeper's Roman-Urdu message -> one JSON ledger entry.
Output: train.jsonl, valid.jsonl, eval.jsonl in chat format ({"messages": [...]}).

The eval split uses customer names, items and phrasings that never appear in
train/valid, so the before/after comparison is on unseen examples.

Usage: python generate_dataset.py --out data --train 1500 --valid 150 --eval 150
"""

import argparse
import json
import random
from pathlib import Path

SYSTEM = (
    "You turn a shopkeeper's Roman Urdu message into one ledger entry. "
    "Reply with JSON only, with exactly these keys: "
    '"type" (one of "udhaar", "payment", "sale", "purchase", "expense"), '
    '"party" (person or supplier name, or null), "item" (standard item name, or null), '
    '"qty" (number or null), "unit" (kg, litre, packet, dozen, bori, piece, or null), '
    '"amount" (rupees as a number, or null).'
)

# Customer / supplier names. Eval names never appear in train/valid.
NAMES_TRAIN = [
    "Ahmed", "Bilal", "Usman", "Hamza", "Ali", "Imran", "Kashif", "Saima", "Nadia",
    "Rizwan", "Faisal", "Shahid", "Ayesha", "Zubair", "Tariq", "Asif", "Naveed",
    "Sana", "Farhan", "Waqas", "Haris", "Rabia", "Javed", "Kamran", "Adnan",
]
NAMES_EVAL = ["Saleem", "Mehwish", "Danish", "Qasim", "Hina", "Yasir", "Ghulam Rasool", "Shazia"]

# canonical item -> spelling variants people actually type
ITEMS_TRAIN = {
    "chawal": ["chawal", "chawl", "chaawal"],
    "cheeni": ["cheeni", "chini", "cheni"],
    "aata": ["aata", "atta", "ata"],
    "ghee": ["ghee", "ghi"],
    "daal": ["daal", "dal", "dhaal"],
    "doodh": ["doodh", "dudh", "dood"],
    "anday": ["anday", "ande", "andey"],
    "chai patti": ["chai patti", "chaye patti", "patti"],
    "sabun": ["sabun", "saabun", "soap"],
    "biscuit": ["biscuit", "biskut", "biscuits"],
    "tel": ["tel", "teil", "cooking oil"],
    "namak": ["namak", "nmk"],
}
ITEMS_EVAL = {
    "besan": ["besan", "baisan"],
    "maida": ["maida", "maidah"],
    "surf": ["surf", "sarf"],
    "masoor daal": ["masoor daal", "masoor dal"],
}

# canonical item -> units it is sold in
UNITS = {
    "chawal": ["kg", "bori"], "cheeni": ["kg", "bori"], "aata": ["kg", "bori"],
    "ghee": ["kg", "packet"], "daal": ["kg"], "doodh": ["litre", "packet"],
    "anday": ["dozen", "piece"], "chai patti": ["packet"], "sabun": ["piece", "packet"],
    "biscuit": ["packet"], "tel": ["litre"], "namak": ["packet", "kg"],
    "besan": ["kg"], "maida": ["kg", "bori"], "surf": ["packet"], "masoor daal": ["kg"],
}
UNIT_WORDS = {
    "kg": ["kg", "kilo", "kilo"], "litre": ["litre", "liter", "ltr"],
    "packet": ["packet", "pkt", "packet"], "dozen": ["dozen", "darjan"],
    "bori": ["bori", "bori"], "piece": ["piece", "adad", "pcs"],
}

EXPENSES = {
    "bijli ka bill": "bijli bill", "bijli bill": "bijli bill", "dukan ka kiraya": "kiraya",
    "kiraya": "kiraya", "chai": "chai", "rickshaw": "rickshaw", "safai wala": "safai",
    "petrol": "petrol",
}

# Urdu number words for amounts (value -> spoken forms)
AMOUNT_WORDS = {
    500: ["paanch sau", "500"], 1000: ["hazar", "aik hazar", "1000"],
    1500: ["dedh hazar", "1500"], 2500: ["dhai hazar", "2500"],
    2000: ["do hazar", "2000"], 5000: ["paanch hazar", "5k", "5000"],
    10000: ["das hazar", "10k", "10,000"],
}

QTY_WORDS = {1: ["1", "aik", "ek"], 2: ["2", "do"], 3: ["3", "teen"], 5: ["5", "paanch"], 10: ["10", "das"]}

PREFIX = ["", "", "", "aaj ", "bhai ", "likho ", "note karo ", "yaar "]
SUFFIX = ["", "", "", " hai", " likh lo", " ok", "."]

TEMPLATES_TRAIN = {
    "udhaar": [
        "{p} ko {q} {u} {i} udhaar diye",
        "{p} ne {q} {u} {i} udhaar liye",
        "{p} ke khate mein {q} {u} {i} likh do",
        "{p} ko {q} {u} {i} diye, paise baad mein dega",
        "{p} ko {q} {u} {i} udhaar diye {a} ke",
        "{p} ke naam {a} ka saman udhaar",
    ],
    "payment": [
        "{p} ne {a} jama karwaye",
        "{p} se {a} wapas mil gaye",
        "{p} ka {a} aa gaya",
        "{p} ne udhaar ke {a} de diye",
    ],
    "sale": [
        "{q} {u} {i} {a} mein becha",
        "cash sale {i} {q} {u} {a}",
        "{q} {u} {i} bik gaye {a} ke",
    ],
    "purchase": [
        "{p} se {q} {u} {i} khareeda {a} ka",
        "{p} se maal aaya {i} {q} {u}",
        "supplier {p} ko {q} {u} {i} ke {a} diye",
    ],
    "expense": [
        "{e} {a} diya",
        "{e} pe {a} lage",
        "kharcha {e} {a}",
        "{e}: {a}",
    ],
}
# phrasings used only in eval
TEMPLATES_EVAL = {
    "udhaar": ["{p} {q} {u} {i} le gaya udhaar pe", "{p} ke hisaab mein {q} {u} {i} daal do"],
    "payment": ["{p} ne {a} ki adaigi kar di", "{p} {a} de gaya hisaab ke"],
    "sale": ["aaj {q} {u} {i} nakad becha {a} ka"],
    "purchase": ["godam ke liye {p} se {q} {u} {i} liya {a} mein"],
    "expense": ["{e} mein {a} kharch hue"],
}


def amount_for(item, qty, unit):
    """A plausible rupee amount, returned as (value, text)."""
    base = {"bori": 4000, "dozen": 300, "litre": 300, "packet": 150, "piece": 60, "kg": 200}[unit]
    value = int(round(base * qty * random.uniform(0.8, 1.3), -1))
    if value >= 1000 and random.random() < 0.4:
        value = int(round(value / 500) * 500)
    if value in AMOUNT_WORDS and random.random() < 0.6:
        return value, random.choice(AMOUNT_WORDS[value])
    text = f"{value:,}" if value >= 1000 and random.random() < 0.3 else str(value)
    return value, random.choice([text, f"Rs {text}", f"{text} rupay"])


def qty_text(q):
    return random.choice(QTY_WORDS.get(q, [str(q)]))


def make_example(names, items, templates):
    kind = random.choice(list(templates))
    tpl = random.choice(templates[kind])
    entry = {"type": kind, "party": None, "item": None, "qty": None, "unit": None, "amount": None}
    fill = {}

    if "{p}" in tpl:
        entry["party"] = random.choice(names)
        fill["p"] = entry["party"] if random.random() < 0.8 else entry["party"].lower()
    if "{i}" in tpl:
        item = random.choice(list(items))
        unit = random.choice(UNITS[item])
        qty = random.choice([1, 2, 3, 5, 10]) if random.random() < 0.6 else random.randint(1, 25)
        entry.update(item=item, qty=qty, unit=unit)
        fill.update(i=random.choice(items[item]), q=qty_text(qty), u=random.choice(UNIT_WORDS[unit]))
    if "{e}" in tpl:
        spoken, canonical = random.choice(list(EXPENSES.items()))
        entry["item"] = canonical
        fill["e"] = spoken
    if "{a}" in tpl:
        if "{i}" in tpl:
            value, text = amount_for(entry["item"], entry["qty"], entry["unit"])
        else:
            value = random.choice(list(AMOUNT_WORDS) + [random.randint(2, 90) * 100])
            text = random.choice(AMOUNT_WORDS.get(value, [str(value), f"Rs {value}"]))
        entry["amount"] = value
        fill["a"] = text

    msg = random.choice(PREFIX) + tpl.format(**fill) + random.choice(SUFFIX)
    if random.random() < 0.15:
        msg = msg.lower()
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": msg.strip()},
            {"role": "assistant", "content": json.dumps(entry, ensure_ascii=False)},
        ]
    }


def build(n, names, items, templates, seen):
    rows = []
    while len(rows) < n:
        ex = make_example(names, items, templates)
        key = ex["messages"][1]["content"].lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append(ex)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--valid", type=int, default=150)
    ap.add_argument("--eval", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    seen = set()
    train = build(args.train, NAMES_TRAIN, ITEMS_TRAIN, TEMPLATES_TRAIN, seen)
    valid = build(args.valid, NAMES_TRAIN, ITEMS_TRAIN, TEMPLATES_TRAIN, seen)
    # eval: unseen names, unseen items and unseen phrasings mixed with known ones
    eval_items = {**ITEMS_EVAL, **ITEMS_TRAIN}
    eval_tpls = {k: TEMPLATES_EVAL[k] + TEMPLATES_TRAIN[k][:1] for k in TEMPLATES_TRAIN}
    evals = build(args.eval, NAMES_EVAL, eval_items, eval_tpls, seen)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("valid", valid), ("eval", evals)]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} examples -> {out / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
