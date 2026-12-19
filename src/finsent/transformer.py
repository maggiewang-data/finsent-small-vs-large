"""Fine-tune a small pretrained transformer (DistilBERT, 66M parameters).

The training loop is written out by hand instead of using Hugging Face's
`Trainer`, so each step of fine-tuning is visible:

    tokenize -> forward pass -> cross-entropy loss -> backward pass
    -> gradient clipping -> optimizer step -> learning-rate schedule

DistilBERT is pretrained on general English; we add a 3-way classification
head and update all weights on the labeled finance sentences.

Why not FinBERT? ProsusAI/finbert was itself trained on Financial PhraseBank,
so testing it here would score it on sentences it has already seen.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .data import LABELS
from .metrics import macro_f1


def fine_tune(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 3e-5,
    max_len: int = 96,
    seed: int = 13,
    log=print,
):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)},
    ).to(device)

    def encode(texts, labels):
        enc = tok(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
        return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(list(labels)))

    train_loader = DataLoader(encode(train_texts, train_labels), batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(train_loader)
    # Warm up over the first 10% of steps, then decay linearly to zero.
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_f1, best_state, history = -1.0, None, []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for input_ids, mask, y in train_loader:
            input_ids, mask, y = input_ids.to(device), mask.to(device), y.to(device)
            out = model(input_ids=input_ids, attention_mask=mask, labels=y)  # loss = cross-entropy
            optimizer.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += out.loss.item() * len(y)
        train_loss = running / len(train_loader.dataset)

        val_logits = predict_logits(model, tok, val_texts, max_len, batch_size, device)
        val_f1 = macro_f1(val_labels, val_logits.argmax(1))
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_macro_f1": round(val_f1, 4)})
        log(f"  epoch {epoch}: train loss {train_loss:.4f}, val macro-F1 {val_f1:.4f}")
        # Early stopping by checkpoint: keep the epoch that did best on VALIDATION,
        # never on test.
        if val_f1 > best_f1:
            best_f1, best_state = val_f1, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    train_seconds = time.perf_counter() - t0
    return FineTuned(model, tok, max_len, batch_size, device, history, train_seconds)


def predict_logits(model, tok, texts, max_len, batch_size, device) -> np.ndarray:
    import torch

    model.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size * 2):
            batch = list(texts[i : i + batch_size * 2])
            enc = tok(batch, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            chunks.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(chunks)


class FineTuned:
    name = "distilbert_finetuned"

    def __init__(self, model, tok, max_len, batch_size, device, history, train_seconds):
        self.model, self.tok = model, tok
        self.max_len, self.batch_size, self.device = max_len, batch_size, device
        self.history, self.train_seconds = history, train_seconds

    def logits(self, texts) -> np.ndarray:
        return predict_logits(self.model, self.tok, list(texts), self.max_len, self.batch_size, self.device)
