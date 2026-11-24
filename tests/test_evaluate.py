from evaluate import norm, parse


def test_parse_plain_json():
    assert parse('{"type": "sale", "amount": 500}') == {"type": "sale", "amount": 500}


def test_parse_strips_think_block():
    raw = '<think>\nAhmed got rice on credit...\n</think>\n{"type": "udhaar", "party": "Ahmed"}'
    assert parse(raw) == {"type": "udhaar", "party": "Ahmed"}


def test_parse_strips_empty_think_block():
    assert parse('<think></think>{"type": "payment"}') == {"type": "payment"}


def test_parse_bad_json_returns_none():
    assert parse('{"type": "sale", "amount": }') is None
    assert parse("Ahmed ko chawal diye") is None
    assert parse("") is None


def test_parse_non_object_json_returns_none():
    assert parse('[{"type": "sale"}]') is None
    assert parse("1500") is None


def test_norm_amounts_with_commas_match_numbers():
    assert norm("1,500") == norm(1500) == norm("1500") == norm(1500.0) == 1500.0
    assert norm("10,000") == norm(10000)


def test_norm_strings_case_and_space():
    assert norm(" Ahmed ") == norm("ahmed")
    assert norm("Chawal") == "chawal"


def test_norm_keeps_null_and_bool_distinct():
    assert norm(None) is None
    assert norm(None) != norm(0)
    assert norm(True) is True
