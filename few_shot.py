# few_shot.py — Few-shot fine-tuning on k labeled target-language samples

import os
import json
import copy
import torch
import matplotlib.pyplot as plt
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
from config import *
from data_loader import get_few_shot_loader, get_eval_loader
from evaluate import compute_metrics


def few_shot_finetune(base_model, model_key: str, tokenizer_name: str,
                      k_values=(10, 25, 50, 100)):
    """
    For each target language, fine-tune a copy of base_model on k labeled samples.
    Sweeps over multiple k values to produce a learning curve.
    Returns a nested dict: {lang: {k: metrics}}
    """
    print(f"\n── Few-shot fine-tuning: {model_key} ──")
    all_results = {}

    for lang in TARGET_LANGS:
        all_results[lang] = {}
        val_loader = get_eval_loader(lang, tokenizer_name)
        print(f"\n  Language: {lang}")

        for k in k_values:
            print(f"    k={k} ...", end=" ", flush=True)
            # Deep-copy so each run starts from the same base model
            model = copy.deepcopy(base_model).to(DEVICE)
            train_loader = get_few_shot_loader(lang, tokenizer_name, k=k)

            optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            total_steps = len(train_loader) * EPOCHS
            scheduler   = get_linear_schedule_with_warmup(
                optimizer, int(total_steps * WARMUP_RATIO), total_steps
            )

            model.train()
            for epoch in range(EPOCHS):
                for batch in train_loader:
                    batch = {k2: v.to(DEVICE) for k2, v in batch.items()}
                    loss  = model(**batch).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            metrics = compute_metrics(model, val_loader)
            all_results[lang][k] = metrics
            print(f"f1={metrics['f1']:.4f}  acc={metrics['accuracy']:.4f}")
            del model  # free GPU memory

    # ── Save results ──────────────────────────────────────────────────────
    out_path = os.path.join(RESULTS_DIR, f"{model_key}_few_shot.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved → {out_path}")

    # ── Plot learning curves ──────────────────────────────────────────────
    _plot_learning_curves(all_results, model_key, k_values)
    return all_results


def _plot_learning_curves(results: dict, model_key: str, k_values):
    fig, axes = plt.subplots(1, len(TARGET_LANGS), figsize=(5 * len(TARGET_LANGS), 4), sharey=True)
    fig.suptitle(f"Few-Shot Learning Curves — {model_key}", fontweight="bold")

    for ax, lang in zip(axes, TARGET_LANGS):
        f1s = [results[lang][k]["f1"] for k in k_values]
        ax.plot(k_values, f1s, marker="o", linewidth=2, color="#4E79A7")
        ax.set_title(lang)
        ax.set_xlabel("k (labeled samples)")
        ax.set_ylabel("F1-score")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, f"{model_key}_few_shot_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved plot → {path}")