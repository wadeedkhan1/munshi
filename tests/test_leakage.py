"""Eval data must never leak into training. Checks the committed data/ files."""

import json
from pathlib import Path

import pytest

from generate_dataset import ITEMS_EVAL, NAMES_EVAL
from make_real_eval import parse_arrow, parse_line

DATA = Path(__file__).resolve().parent.parent / "data"


def load(name):
    path = DATA / f"{name}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def inputs(rows):
    return {r["messages"][1]["content"].strip().lower() for r in rows}


def golds(rows):
    return [json.loads(r["messages"][2]["content"]) for r in rows]


@pytest.fixture(scope="module")
def train_valid():
    return load("train") + load("valid")


@pytest.mark.parametrize("eval_name", ["eval", "real_eval"])
def test_no_eval_input_in_train_or_valid(train_valid, eval_name):
    leaked = inputs(load(eval_name)) & inputs(train_valid)
    assert not leaked, f"{eval_name} messages found in train/valid: {sorted(leaked)[:5]}"


def test_no_valid_input_in_train():
    assert not inputs(load("valid")) & inputs(load("train"))


def test_eval_only_names_and_items_never_in_training(train_valid):
    entries = golds(train_valid)
    assert not {e["party"] for e in entries} & set(NAMES_EVAL)
    assert not {e["item"] for e in entries} & set(ITEMS_EVAL)


def test_every_split_has_all_five_types():
    for name in ("train", "valid", "eval"):
        assert {e["type"] for e in golds(load(name))} == {"udhaar", "payment", "sale", "purchase", "expense"}


def test_real_eval_line_format():
    msg, entry = parse_line("Ahmed ko 5 kilo chawal udhaar diye | udhaar | Ahmed | chawal | 5 | kg | -")
    assert msg == "Ahmed ko 5 kilo chawal udhaar diye"
    assert entry == {"type": "udhaar", "party": "Ahmed", "item": "chawal", "qty": 5, "unit": "kg", "amount": None}
    with pytest.raises(ValueError):
        parse_line("Bilal ne 2000 diye | gift | Bilal | - | - | - | 2000")


def test_real_eval_arrow_format():
    msg, entry = parse_arrow("Mumtaz se 2000 mil gaye ",
                             '  -> {"type": "payment", "party": "Mumtaz", "item": null, "qty": null, "unit": null, "amount": 2000}')
    assert msg == "Mumtaz se 2000 mil gaye"
    assert entry == {"type": "payment", "party": "Mumtaz", "item": None, "qty": None, "unit": None, "amount": 2000}
    for bad in ['-> {"type": "gift", "party": null, "item": null, "qty": null, "unit": null, "amount": 1}',
                '-> {"type": "sale", "party": null, "item": null, "qty": "5", "unit": null, "amount": 1}',
                '-> {"type": "sale", "amount": 1}',
                '-> not json']:
        with pytest.raises(ValueError):
            parse_arrow("x", bad)


def test_system_prompt_file_matches_training_prompt():
    from generate_dataset import SYSTEM
    prompt = (DATA.parent / "system_prompt.txt").read_text(encoding="utf-8").strip()
    assert prompt == SYSTEM
    assert all(r["messages"][0]["content"] == SYSTEM for r in load("eval"))


def test_modelfile_system_matches_training_prompt():
    from generate_dataset import SYSTEM
    text = (DATA.parent / "Modelfile").read_text(encoding="utf-8")
    assert text.split('SYSTEM """', 1)[1].split('"""', 1)[0] == SYSTEM
