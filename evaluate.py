# evaluate.py — Evaluation utilities and zero-shot cross-lingual testing

import json
import os
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score, f1_score
)
from tqdm import tqdm
from config import *
from data_loader import get_eval_loader


def compute_metrics(model, loader, threshold: float = 0.5):
    """Run inference on a DataLoader and return a metrics dict."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in loader:
            batch  = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            probs  = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            preds  = (probs >= threshold).astype(int)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)

    # Debug: show prediction distribution
    preds_arr = np.array(all_preds)
    print(f"      pred dist: {{0: {(preds_arr==0).sum()}, 1: {(preds_arr==1).sum()}}}")

    p, r, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = float("nan")

    return {
        "accuracy":  float(accuracy_score(all_labels, all_preds)),
        "precision": float(p),
        "recall":    float(r),
        "f1":        float(f1),
        "auc_roc":   float(auc),
    }


def find_best_threshold(model, loader):
    """Find the probability threshold that maximises macro F1."""
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            batch  = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            probs  = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.05):
        preds = (np.array(all_probs) >= t).astype(int)
        f = f1_score(all_labels, preds, average="macro", zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, float(t)
    print(f"  Best threshold: {best_t:.2f}  (macro F1={best_f1:.4f})")
    return best_t


def zero_shot_eval(model, model_key: str, tokenizer_name: str):
    """
    Evaluate a fine-tuned model zero-shot on all target languages.
    Calibrates decision threshold on English val set first.
    """
    results = {}
    print(f"\n── Zero-shot eval: {model_key} ──")

    # Calibrate threshold on a small English validation slice
    en_loader = get_eval_loader(TRAIN_LANG, tokenizer_name, max_samples=500)
    threshold = find_best_threshold(model, en_loader)

    for lang in ALL_LANGS:
        loader  = get_eval_loader(lang, tokenizer_name)
        metrics = compute_metrics(model, loader, threshold=threshold)
        results[lang] = metrics
        print(
            f"  {lang}: acc={metrics['accuracy']:.4f}  "
            f"f1={metrics['f1']:.4f}  auc={metrics['auc_roc']:.4f}"
        )

    out_path = os.path.join(RESULTS_DIR, f"{model_key}_zero_shot.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved → {out_path}")
    return results


def print_results_table(all_results: dict):
    langs  = ALL_LANGS
    metric = "f1"
    col_w  = 14

    header = f"{'Setting':<28}" + "".join(f"{l:>{col_w}}" for l in langs)
    print("\n" + "=" * len(header))
    print("  F1-Score Comparison Table")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for setting, lang_metrics in all_results.items():
        row = f"{setting:<28}"
        for lang in langs:
            val = lang_metrics.get(lang, {}).get(metric, float("nan"))
            row += f"{val:>{col_w}.4f}"
        print(row)
    print("=" * len(header))