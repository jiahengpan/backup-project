# xai_analysis.py — Explainability: attention heatmaps + SHAP token importance

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from config import *

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("shap not installed — SHAP analysis unavailable. Install with: pip install shap")


# ── Sample sentences (negations in each language) ─────────────────────────
NEGATION_EXAMPLES = {
    "english": [
        "The product is not bad at all, I really liked it.",
        "I would not recommend this to anyone.",
    ],
    "spanish": [
        "El producto no es malo, me gustó bastante.",
        "No lo recomendaría a nadie.",
    ],
    "chinese": [
        "这个产品不差，我很喜欢。",
        "我不会向任何人推荐这个。",
    ],
    "arabic": [
        "المنتج ليس سيئاً، أحببته كثيراً.",
        "لن أوصي بهذا لأحد.",
    ],
}


# ── Attention heatmap ─────────────────────────────────────────────────────
def plot_attention_heatmap(model, tokenizer, sentence: str, lang: str,
                           model_key: str, idx: int = 0):
    """
    Visualise mean attention weights of the last layer across all heads.
    Highlights tokens the model focuses on.
    """
    inputs  = tokenizer(sentence, return_tensors="pt", truncation=True,
                        max_length=MAX_SEQ_LEN).to(DEVICE)
    tokens  = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    model.eval()
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    # Last layer, all heads → average → (seq_len, seq_len)
    attn = outputs.attentions[-1][0].mean(dim=0).cpu().numpy()

    # CLS row: attention FROM [CLS] TO all tokens — proxy for token importance
    cls_attn = attn[0]

    fig, ax = plt.subplots(figsize=(max(6, len(tokens) * 0.6), 2.5))
    im = ax.imshow(cls_attn[np.newaxis, :], aspect="auto",
                   cmap="YlOrRd", vmin=0, vmax=cls_attn.max())
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=9)
    ax.set_yticks([])
    ax.set_title(f"Attention [CLS→tokens] | {model_key} | {lang}\n\"{sentence[:60]}...\"",
                 fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.02)
    plt.tight_layout()

    fname = f"{model_key}_attention_{lang}_{idx}.png"
    path  = os.path.join(PLOT_DIR, fname)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def run_attention_analysis(model, model_key: str, tokenizer_name: str):
    print(f"\n── Attention analysis: {model_key} ──")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    for lang, sentences in NEGATION_EXAMPLES.items():
        for i, sent in enumerate(sentences):
            plot_attention_heatmap(model, tokenizer, sent, lang, model_key, idx=i)


# ── SHAP token attributions ───────────────────────────────────────────────
def run_shap_analysis(model_path: str, model_key: str, tokenizer_name: str,
                      n_samples: int = 20):
    """
    Use SHAP's partition explainer with a text pipeline to compute token-level
    SHAP values for negation examples.
    """
    if not HAS_SHAP:
        return

    print(f"\n── SHAP analysis: {model_key} ──")
    clf = pipeline(
        "text-classification",
        model=model_path,
        tokenizer=tokenizer_name,
        device=0 if DEVICE == "cuda" else -1,
        top_k=None,
    )
    explainer = shap.Explainer(clf)

    for lang, sentences in NEGATION_EXAMPLES.items():
        print(f"  Computing SHAP for [{lang}] ...")
        shap_values = explainer(sentences[:1])   # 1 example to keep it fast

        fig, ax = plt.subplots(figsize=(10, 3))
        shap.plots.text(shap_values[0], display=False)
        fname = f"{model_key}_shap_{lang}.png"
        path  = os.path.join(PLOT_DIR, fname)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"    Saved → {path}")