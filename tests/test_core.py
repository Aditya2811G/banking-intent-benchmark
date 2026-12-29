import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.data_loader import api_subset
from src.metrics import machine_cost_per_1000, score, token_cost_per_1000, wilson_interval
from src.prompting import build_system_prompt, parse_answer
from tests.conftest import LABELS, frame


def test_subset_is_fixed_and_grows_without_changing():
    cfg, test = load_config(), pd.DataFrame({"x": range(3080)})
    cfg["data"]["api_subset_size"] = 100
    small = api_subset(test, cfg)
    cfg["data"]["api_subset_size"] = 300
    big = api_subset(test, cfg)
    assert len(set(small)) == 100
    assert np.array_equal(small, big[:100])


def test_costs_match_hand_calculation():
    # 1,000 in at $0.50/M + 100 out at $2/M = $0.0007 per query = $0.70 per 1,000
    assert token_cost_per_1000(1000, 100, {"input_per_million": .5, "output_per_million": 2}) == pytest.approx(0.7)
    # 36 ms x 1,000 queries = 36 s = 0.01 h; at $1/h that is $0.01
    assert machine_cost_per_1000(36, 1.0) == pytest.approx(0.01)


def test_score_and_macro_f1():
    df = pd.DataFrame({"gold": ["a", "a", "a", "b"], "pred": ["a", "a", "a", "INVALID"],
                       "latency_ms": [1, 2, 3, 4]})
    s = score(df)
    assert s["accuracy"] == 0.75
    assert s["macro_f1"] == 0.5  # (F1 of a = 1, F1 of b = 0) / 2
    assert s["invalid"] == 1
    low, high = wilson_interval(90, 100)
    assert low == pytest.approx(0.8256, abs=1e-3) and high == pytest.approx(0.9448, abs=1e-3)


@pytest.mark.parametrize("raw,expected", [
    ("card_arrival", "card_arrival"), (" `Card arrival`.\n", "card_arrival"),
    ("Intent: card_arrival", "card_arrival"), ("reverted_card_payment", "reverted_card_payment?"),
    ("refund_not_showing_up", "Refund_not_showing_up"),
    ("card_arrival or lost card", "INVALID"), ("", "INVALID"), (None, "INVALID"),
])
def test_parse_answer(raw, expected):
    assert parse_answer(raw, LABELS) == expected


def test_few_shot_has_one_example_per_intent():
    prompt = build_system_prompt(LABELS, frame(30))
    assert prompt.count("Query:") == 3
    assert all(f"Intent: {name}" in prompt for name in LABELS)
