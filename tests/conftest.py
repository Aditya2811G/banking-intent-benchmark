import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LABELS = ["Refund_not_showing_up", "card_arrival", "reverted_card_payment?"]


def frame(n):
    rows = [(f"{['refund', 'card', 'reverted'][i % 3]} question number {i}", LABELS[i % 3], i % 3)
            for i in range(n)]
    return pd.DataFrame(rows, columns=["text", "category", "label"])


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    """Small fake dataset; output goes to a temp folder, never to the real reports/."""
    from src import metrics, prompting
    monkeypatch.setattr(metrics, "REPORTS", tmp_path)
    monkeypatch.setattr(prompting, "REPORTS", tmp_path)
    monkeypatch.setattr(prompting, "load_splits", lambda cfg: (frame(30), frame(9), frame(12), LABELS))
    return tmp_path
