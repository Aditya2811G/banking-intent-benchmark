"""Trains tiny random models with the real training code. Skipped without PyTorch."""
import json

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from src import finetune, metrics
from tests.conftest import LABELS, frame


@pytest.fixture
def tiny_models(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import (DistilBertConfig, DistilBertForSequenceClassification,
                              PreTrainedTokenizerFast, Qwen3Config, Qwen3ForSequenceClassification)
    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(frame(200)["text"], trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]"]))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                   model_input_names=["input_ids", "attention_mask"])
    v = len(fast)
    nets = {
        "distilbert": DistilBertForSequenceClassification(DistilBertConfig(
            vocab_size=v, dim=32, hidden_dim=64, n_layers=1, n_heads=2, num_labels=3)),
        "lora": Qwen3ForSequenceClassification(Qwen3Config(
            vocab_size=v, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, head_dim=16, pad_token_id=0, num_labels=3)),
    }
    for name, net in nets.items():
        net.save_pretrained(tmp_path / name)
        fast.save_pretrained(tmp_path / name)
    return tmp_path


@pytest.mark.parametrize("kind", ["distilbert", "lora"])
def test_training_learns_saves_and_reloads(kind, tiny_models, monkeypatch, tmp_path):
    out = tmp_path / "out"
    monkeypatch.setattr(metrics, "REPORTS", out)
    monkeypatch.setattr(finetune, "ROOT", tmp_path)
    monkeypatch.setattr(finetune, "load_splits", lambda cfg: (frame(120), frame(30), frame(30), LABELS))
    monkeypatch.setattr(finetune.torch.cuda, "is_available", lambda: False)
    cfg = {"seed": 42, kind: {
        "model_id": str(tiny_models / kind), "epochs": 6, "batch_size": 8, "learning_rate": 0.01,
        "max_length": 32, "r": 8, "alpha": 16, "dropout": 0.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}}
    finetune.run(kind, cfg, allow_cpu=True)

    rows = pd.read_csv(out / f"{kind}_predictions.csv")
    assert (rows["gold"] == rows["pred"]).mean() > 0.9  # the task is easy: it must be learned
    meta = json.loads((out / f"{kind}_run.json").read_text())
    if kind == "lora":
        assert meta["trainable_weights"] < meta["total_weights"]
    else:
        assert meta["trainable_weights"] == meta["total_weights"]

    # The saved model gives the same answers as the one we measured.
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    folder = tmp_path / "models" / kind
    if kind == "lora":
        from peft import PeftModel
        base = AutoModelForSequenceClassification.from_pretrained(str(tiny_models / kind), num_labels=3)
        model = PeftModel.from_pretrained(base, folder)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(folder)
    preds = finetune.predict(model, AutoTokenizer.from_pretrained(folder),
                             frame(30)["text"].tolist(), cfg[kind], "cpu", batch_size=1)
    assert [LABELS[p] for p in preds] == rows["pred"].tolist()
