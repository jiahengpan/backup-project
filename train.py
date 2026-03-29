# train.py — Fine-tune mBERT / XLM-R on English sentiment data

import os
import torch
import json
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from tqdm import tqdm
from config import *
from data_loader import get_train_loader, get_eval_loader
from evaluate import compute_metrics


def train_model(model_key: str):
    """
    Fine-tune the specified model on English training data.
    Saves best checkpoint and returns path.
    """
    model_name = MODELS[model_key]
    print(f"\n{'='*60}")
    print(f"  Training: {model_key} ({model_name})")
    print(f"{'='*60}")

    torch.manual_seed(SEED)

    # ── Data ──────────────────────────────────────────────────────────────
    train_loader = get_train_loader(model_name)
    val_loader   = get_eval_loader(TRAIN_LANG, model_name, max_samples=1000)

    # ── Model ─────────────────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    ).to(DEVICE)

    # ── Optimizer & scheduler ─────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps   = len(train_loader) * EPOCHS
    warmup_steps  = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_f1   = 0.0
    save_path = os.path.join(MODEL_SAVE_DIR, model_key)

    history = []
    for epoch in range(1, EPOCHS + 1):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [train]"):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**batch)
            loss    = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # ── Validate ──────────────────────────────────────────────────────
        metrics = compute_metrics(model, val_loader)
        print(f"  Epoch {epoch} | loss={avg_loss:.4f} | val_f1={metrics['f1']:.4f} | val_acc={metrics['accuracy']:.4f}")
        history.append({"epoch": epoch, "loss": avg_loss, **metrics})

        # ── Checkpoint ────────────────────────────────────────────────────
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            model.save_pretrained(save_path)
            AutoTokenizer.from_pretrained(model_name).save_pretrained(save_path)
            print(f"  ✓ Saved best model (f1={best_f1:.4f})")

    # Save training history
    with open(os.path.join(RESULTS_DIR, f"{model_key}_train_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Best val F1: {best_f1:.4f}  →  {save_path}")
    return save_path