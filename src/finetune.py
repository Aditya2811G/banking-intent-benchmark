"""Approaches 2 and 3: full fine-tuning of DistilBERT, and LoRA on a small LLM.

Both use the same training loop. The only difference is which weights may change:
  DistilBERT -> all of them
  LoRA       -> small added matrices + the new 77-way output layer
"""
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.config_loader import ROOT
from src.data_loader import load_splits
from src.metrics import save_run


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build(kind: str, c: dict, n_labels: int):
    tokenizer = AutoTokenizer.from_pretrained(c["model_id"])
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        c["model_id"], num_labels=n_labels, dtype=torch.float32)
    model.config.pad_token_id = tokenizer.pad_token_id
    commit = getattr(model.config, "_commit_hash", None)
    if kind == "lora":
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=c["r"], lora_alpha=c["alpha"],
            lora_dropout=c["dropout"], target_modules=c["target_modules"]))
    return tokenizer, model, commit


def _autocast(device: str):
    # fp16 on the GPU: half the memory traffic, much faster on a T4.
    return torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda")


@torch.inference_mode()
def predict(model, tokenizer, texts, c, device, batch_size=64):
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], truncation=True, padding=True,
                          max_length=c["max_length"], return_tensors="pt").to(device)
        with _autocast(device):
            logits = model(**batch).logits
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Model produced NaN/inf logits.")
        out.extend(logits.argmax(-1).tolist())
    return out


def train_model(model, tokenizer, train, val, c, device, seed):
    set_seed(seed)

    def collate(rows):
        texts, labels = zip(*rows)
        batch = tokenizer(list(texts), truncation=True, padding=True,
                          max_length=c["max_length"], return_tensors="pt")
        batch["labels"] = torch.tensor(labels)
        return batch

    loader = DataLoader(list(zip(train["text"], train["label"])), shuffle=True,
                        batch_size=c["batch_size"], collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=c["learning_rate"], weight_decay=0.01)
    steps = len(loader) * c["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best_f1, best_weights, history = -1.0, None, []
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        started, total = time.time(), 0.0
        for batch in loader:
            batch = batch.to(device)
            with _autocast(device):
                loss = model(**batch).loss          # 1. forward pass: how wrong are we?
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss became {loss.item()} in epoch {epoch}.")
            scaler.scale(loss).backward()           # 2. backward pass: which way to move?
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0)
            scaler.step(optimizer)                  # 3. move the trainable weights
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            total += loss.item()
        f1 = f1_score(val["label"], predict(model, tokenizer, val["text"].tolist(), c, device),
                      average="macro")
        history.append({"epoch": epoch, "train_loss": total / len(loader), "val_macro_f1": f1})
        print(f"epoch {epoch}: train loss {total / len(loader):.4f}  "
              f"validation macro-F1 {f1:.4f}  ({time.time() - started:.0f}s)")
        if f1 > best_f1:
            best_f1 = f1
            best_weights = {n: p.detach().cpu().clone() for n, p in trainable.items()}

    with torch.no_grad():                           # go back to the best epoch
        for n, p in trainable.items():
            p.copy_(best_weights[n])
    return best_f1, history


def run(kind: str, cfg: dict, allow_cpu: bool = False) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not allow_cpu:
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    c = cfg[kind]
    train, val, test, labels = load_splits(cfg)
    set_seed(cfg["seed"])  # the new output layer (and LoRA matrices) start random
    tokenizer, model, commit = build(kind, c, len(labels))
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"{c['model_id']}: training {n_train:,} of {n_total:,} weights "
          f"({100 * n_train / n_total:.2f}%)")

    started = time.time()
    best_f1, history = train_model(model, tokenizer, train, val, c, device, cfg["seed"])
    minutes = (time.time() - started) / 60

    out_dir = ROOT / "models" / kind
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    if kind == "lora":
        model = model.merge_and_unload()  # fold LoRA into the base weights: no extra latency

    predict(model, tokenizer, test["text"].head(20).tolist(), c, device, batch_size=1)  # warm-up
    rows = []
    for i, (text, gold) in enumerate(zip(test["text"], test["category"])):
        start = time.perf_counter()
        pred = predict(model, tokenizer, [text], c, device, batch_size=1)[0]
        rows.append((i, gold, labels[pred], (time.perf_counter() - start) * 1000))

    short = c["model_id"].split("/")[-1]
    save_run(kind, pd.DataFrame(rows, columns=["test_row", "gold", "pred", "latency_ms"]), {
        "label": f"{short} (LoRA)" if kind == "lora" else f"{short} (fine-tuned)",
        "approach": kind,
        "model_id": c["model_id"],
        "model_commit": commit,
        "settings": dict(c),
        "trainable_weights": n_train,
        "total_weights": n_total,
        "training_minutes": minutes,
        "history": history,
        "validation_macro_f1": best_f1,
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "price_key": "gpu" if device == "cuda" else "cpu",
    })
