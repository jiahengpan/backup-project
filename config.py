# config.py — Central configuration for the entire pipeline

import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR      = os.path.join(BASE_DIR, "outputs")
MODEL_SAVE_DIR  = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR        = os.path.join(OUTPUT_DIR, "plots")
RESULTS_DIR     = os.path.join(OUTPUT_DIR, "results")

for d in [OUTPUT_DIR, MODEL_SAVE_DIR, PLOT_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Models ─────────────────────────────────────────────────────────────────
MODELS = {
    "mbert":   "bert-base-multilingual-cased",
    "xlmr":    "xlm-roberta-base",
}

# ── Data ───────────────────────────────────────────────────────────────────
DATASET_NAME    = "cardiffnlp/tweet_sentiment_multilingual"
TRAIN_LANG      = "english"
TARGET_LANGS    = ["spanish", "chinese", "arabic"]
ALL_LANGS       = [TRAIN_LANG] + TARGET_LANGS

MAX_SAMPLES_TRAIN   = 5_000    # per language (this dataset is smaller)
MAX_SAMPLES_EVAL    = 1_000
FEW_SHOT_K          = 100

# Labels: 0=negative, 1=neutral, 2=positive → binary, skip neutral
LABEL_MAP = {0: 0, 2: 1}

# ── Training ───────────────────────────────────────────────────────────────
MAX_SEQ_LEN     = 128
BATCH_SIZE      = 32
EPOCHS          = 3
LEARNING_RATE   = 2e-5
WARMUP_RATIO    = 0.1
WEIGHT_DECAY    = 0.01
SEED            = 42

# ── LoRA ───────────────────────────────────────────────────────────────────
LORA_R          = 8
LORA_ALPHA      = 16
LORA_DROPOUT    = 0.1
LORA_TARGET_MODULES = ["query", "value"]   # attention projection layers
LORA_EPOCHS     = 3
LORA_LR         = 3e-4

# ── Embedding Visualization ────────────────────────────────────────────────
EMBED_SAMPLES_PER_LANG  = 300   # samples to visualize per language
TSNE_PERPLEXITY         = 30
UMAP_N_NEIGHBORS        = 15

# ── Device ────────────────────────────────────────────────────────────────
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"