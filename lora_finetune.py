# lora_finetune.py — Parameter-Efficient Fine-Tuning with LoRA (PEFT)

import os
import json
import torch
import matplotlib.pyplot as plt
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
from config import *
from data_loader import get_few_shot_loader, get_train_loader, get_eval_loader
from evaluate import compute_metrics

try:
    from peft import (
        get_peft_model, LoraConfig, TaskType,
        PeftModel, PeftConfig
    )
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False
    print("peft not installed — LoRA unavailable. Install with: pip install peft")


def _make_lora_model(base_model_path: str):
    """Wrap a saved HF model with LoRA adapters."""
    base = AutoModelForSequenceClassification.from_pretrained(base_model_path, num_labels=2)
    cfg  = LoraConfig(
        task_type       = TaskType.SEQ_CLS,
        r               = LORA_R,
        lora_alpha      = LORA_ALPHA,
        lora_dropout    = LORA_DROPOUT,
        target_modules  = LORA_TARGET_MODULES,
        bias            = "none",
    )
    model = get_peft_model(base, cfg)
    model.print_trainable_parameters()
    return model


def _count_params(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def lora_finetune_lang(base_model_path: str, model_key: str, tokenizer_name: str,
                       use_few_shot: bool = True):
    """
    Fine-tune LoRA adapters on each target language.
    use_few_shot=True → FEW_SHOT_K samples; False → full train split.
    Returns {lang: metrics}.
    """
    if not HAS_PEFT:
        print("Skipping LoRA: peft not installed.")
        return {}

    print(f"\n── LoRA fine-tuning: {model_key} ──")
    results       = {}
    param_summary = {}

    for lang in TARGET_LANGS:
        print(f"\n  Language: {lang}")
        model = _make_lora_model(base_model_path).to(DEVICE)
        total, trainable = _count_params(model)
        param_summary[lang] = {
            "total_params":     total,
            "trainable_params": trainable,
            "trainable_pct":    round(trainable / total * 100, 3),
        }
        print(f"    Trainable params: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")

        if use_few_shot:
            train_loader = get_few_shot_loader(lang, tokenizer_name)
        else:
            train_loader = get_train_loader(tokenizer_name)   # English train (cross-domain)
        val_loader = get_eval_loader(lang, tokenizer_name)

        optimizer   = AdamW(model.parameters(), lr=LORA_LR, weight_decay=WEIGHT_DECAY)
        total_steps = len(train_loader) * LORA_EPOCHS
        scheduler   = get_linear_schedule_with_warmup(
            optimizer, int(total_steps * WARMUP_RATIO), total_steps
        )

        model.train()
        for epoch in range(1, LORA_EPOCHS + 1):
            epoch_loss = 0.0
            for batch in tqdm(train_loader, desc=f"    Epoch {epoch}/{LORA_EPOCHS}"):
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                loss  = model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                epoch_loss += loss.item()
            print(f"    Epoch {epoch} loss={epoch_loss/len(train_loader):.4f}")

        metrics = compute_metrics(model, val_loader)
        results[lang] = metrics
        print(f"    → f1={metrics['f1']:.4f}  acc={metrics['accuracy']:.4f}")

        # Save LoRA adapter
        save_path = os.path.join(MODEL_SAVE_DIR, f"{model_key}_lora_{lang}")
        model.save_pretrained(save_path)
        del model

    # ── Save results ──────────────────────────────────────────────────────
    out = {"metrics": results, "params": param_summary}
    out_path = os.path.join(RESULTS_DIR, f"{model_key}_lora.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved → {out_path}")
    return results


def compare_full_vs_lora(full_results: dict, lora_results: dict, model_key: str):
    """Bar chart: zero-shot vs few-shot vs LoRA per language."""
    langs = TARGET_LANGS
    x     = range(len(langs))
    w     = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([i - w for i in x], [full_results.get(l, {}).get("f1", 0) for l in langs],
           w, label="Zero-shot", color="#4E79A7")
    ax.bar(x,                  [lora_results.get(l, {}).get("f1", 0) for l in langs],
           w, label="LoRA",      color="#F28E2B")

    ax.set_xticks(list(x)); ax.set_xticklabels(langs, fontsize=12)
    ax.set_ylabel("F1-score"); ax.set_ylim(0, 1)
    ax.set_title(f"Zero-shot vs LoRA — {model_key}", fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, f"{model_key}_lora_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved plot → {path}")