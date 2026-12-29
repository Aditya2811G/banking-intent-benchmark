"""Download Banking77, check it, and make the splits every model shares."""
import hashlib
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config_loader import ROOT


def _fetch(name: str, cfg: dict):
    path = ROOT / "data" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(f"{cfg['data']['base_url']}/{name}", timeout=60) as r:
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != cfg["data"]["sha256"][name]:
        raise ValueError(f"{path} does not match the pinned checksum. Delete it and retry.")
    return pd.read_csv(path)


def load_splits(cfg: dict):
    """Return train, val, test frames (text, category, label) and the label names."""
    full, test = _fetch("train.csv", cfg), _fetch("test.csv", cfg)
    labels = sorted(full["category"].unique())
    to_id = {name: i for i, name in enumerate(labels)}
    for df in (full, test):
        df["label"] = df["category"].map(to_id)
    train, val = train_test_split(
        full, test_size=cfg["data"]["val_fraction"],
        random_state=cfg["seed"], stratify=full["label"],
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test, labels


def api_subset(test: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Row numbers of the test queries sent to APIs.

    We shuffle all test rows once with the seed and take the first N. Raising N
    later keeps the earlier rows, so finished API calls are never wasted.
    """
    order = np.random.default_rng(cfg["seed"]).permutation(len(test))
    return order[: cfg["data"]["api_subset_size"]]


def describe(cfg: dict) -> None:
    train, val, test, labels = load_splits(cfg)
    print(f"train={len(train)}  val={len(val)}  test={len(test)}  intents={len(labels)}")
    seen = set(pd.concat([train, val])["text"].str.lower().str.strip())
    overlap = test["text"].str.lower().str.strip().isin(seen).sum()
    print(f"test queries that also appear in the training file: {overlap}")
    for _, row in train.head(3).iterrows():
        print(f"  {row['text']!r} -> {row['category']}")
