# embeddings.py — Extract hidden-state embeddings and visualize with t-SNE / UMAP

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.manifold import TSNE
from tqdm import tqdm
from config import *
from data_loader import get_eval_loader

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("umap-learn not installed — skipping UMAP plots. Install with: pip install umap-learn")


# ── Extraction ────────────────────────────────────────────────────────────
def extract_embeddings(model, tokenizer_name: str, samples_per_lang: int = EMBED_SAMPLES_PER_LANG):
    """
    Extract [CLS] token embeddings from the last hidden state for each language.
    Returns arrays of shape (N, hidden_size) along with language and label arrays.
    """
    model.eval()
    all_embs, all_langs, all_labels = [], [], []

    for lang in ALL_LANGS:
        loader = get_eval_loader(lang, tokenizer_name, max_samples=samples_per_lang)
        lang_embs, lang_labels = [], []

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"  Extracting [{lang}]"):
                labels = batch.pop("labels")
                batch  = {k: v.to(DEVICE) for k, v in batch.items()}
                outputs = model(**batch, output_hidden_states=True)
                # [CLS] = first token of last hidden layer
                cls = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
                lang_embs.append(cls)
                lang_labels.extend(labels.numpy())

        embs = np.concatenate(lang_embs, axis=0)[:samples_per_lang]
        all_embs.append(embs)
        all_langs.extend([lang] * len(embs))
        all_labels.extend(lang_labels[:samples_per_lang])

    return np.concatenate(all_embs, axis=0), np.array(all_langs), np.array(all_labels)


# ── Cosine similarity ─────────────────────────────────────────────────────
def cross_lingual_cosine(embs: np.ndarray, langs: np.ndarray):
    """Print average cosine similarity between EN embeddings and each target language."""
    from numpy.linalg import norm

    en_embs = embs[langs == TRAIN_LANG]
    en_mean = en_embs.mean(axis=0)
    en_mean /= norm(en_mean) + 1e-9

    print("\n  Cross-lingual cosine similarity (mean centroid vs EN):")
    for lang in TARGET_LANGS:
        tgt_embs = embs[langs == lang]
        tgt_mean = tgt_embs.mean(axis=0)
        tgt_mean /= norm(tgt_mean) + 1e-9
        sim = float(np.dot(en_mean, tgt_mean))
        print(f"    EN ↔ {lang}: {sim:.4f}")


# ── Plotting helpers ───────────────────────────────────────────────────────
LANG_COLORS  = {"english": "#4E79A7", "spanish": "#F28E2B", "chinese": "#E15759", "arabic": "#76B7B2"}
LABEL_SHAPES = {0: "o", 1: "^"}   # neg=circle, pos=triangle


def _scatter(coords, langs, labels, title, filename):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for ax, color_by, legend_title in zip(axes, ["language", "sentiment"], ["Language", "Sentiment"]):
        for lang in ALL_LANGS:
            for lbl in [0, 1]:
                mask = (langs == lang) & (labels == lbl)
                if not mask.any():
                    continue
                if color_by == "language":
                    c = LANG_COLORS[lang]
                    label_str = lang if lbl == 0 else "_nolegend_"
                else:
                    c = "#2CA02C" if lbl == 1 else "#D62728"
                    label_str = ("positive" if lbl == 1 else "negative") if lang == ALL_LANGS[0] else "_nolegend_"
                ax.scatter(
                    coords[mask, 0], coords[mask, 1],
                    c=c, marker=LABEL_SHAPES[lbl],
                    s=18, alpha=0.6, linewidths=0, label=label_str
                )
        ax.legend(title=legend_title, fontsize=8, markerscale=1.5)
        ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved plot → {path}")


def plot_tsne(embs, langs, labels, model_key: str):
    print(f"\n  Running t-SNE for {model_key}...")
    reducer = TSNE(n_components=2, perplexity=TSNE_PERPLEXITY, random_state=SEED, n_jobs=-1)
    coords  = reducer.fit_transform(embs)
    _scatter(coords, langs, labels,
             f"t-SNE: {model_key}", f"{model_key}_tsne.png")


def plot_umap(embs, langs, labels, model_key: str):
    if not HAS_UMAP:
        return
    print(f"\n  Running UMAP for {model_key}...")
    reducer = umap.UMAP(n_neighbors=UMAP_N_NEIGHBORS, random_state=SEED)
    coords  = reducer.fit_transform(embs)
    _scatter(coords, langs, labels,
             f"UMAP: {model_key}", f"{model_key}_umap.png")


# ── Entry point ───────────────────────────────────────────────────────────
def run_embedding_analysis(model, model_key: str, tokenizer_name: str):
    print(f"\n── Embedding analysis: {model_key} ──")
    embs, langs, labels = extract_embeddings(model, tokenizer_name)
    cross_lingual_cosine(embs, langs)
    plot_tsne(embs, langs, labels, model_key)
    plot_umap(embs, langs, labels, model_key)