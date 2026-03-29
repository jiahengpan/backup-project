# data_loader.py — Direct Parquet download, no HuggingFace dataset scripts
#
# English  : stanfordnlp/sst2 (binary 0/1)
# Spanish  : amazon es — stars 0-4, we keep only 0-1 (neg) and 3-4 (pos), skip 2
# Chinese  : amazon zh — same
# Arabic   : Helsinki-NLP/tatoeba-challenge ar (no sentiment) →
#            fallback: use XLM-R-compatible public arabic sentiment CSV

import os
import random
import requests
import pandas as pd
import torch
from io import BytesIO
from requests.exceptions import HTTPError as RequestsHTTPError
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from config import *

CACHE_DIR = os.path.join(BASE_DIR, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ── Verified Parquet URLs ─────────────────────────────────────────────────
PARQUET_URLS = {
    "english": {
        "train": "https://huggingface.co/datasets/stanfordnlp/sst2/resolve/main/data/train-00000-of-00001.parquet",
        "test":  "https://huggingface.co/datasets/stanfordnlp/sst2/resolve/main/data/validation-00000-of-00001.parquet",
    },
    "spanish": {
        "train": "https://huggingface.co/datasets/mteb/AmazonReviewsClassification/resolve/refs%2Fconvert%2Fparquet/es/train/0000.parquet",
        "test":  "https://huggingface.co/datasets/mteb/AmazonReviewsClassification/resolve/refs%2Fconvert%2Fparquet/es/test/0000.parquet",
    },
    "chinese": {
        "train": "https://huggingface.co/datasets/mteb/AmazonReviewsClassification/resolve/refs%2Fconvert%2Fparquet/zh/train/0000.parquet",
        "test":  "https://huggingface.co/datasets/mteb/AmazonReviewsClassification/resolve/refs%2Fconvert%2Fparquet/zh/test/0000.parquet",
    },
    # OCA (Opinion Corpus for Arabic) — public, no auth required
    "arabic": {
        "train": "https://huggingface.co/datasets/iabufarha/ar_sarcasm/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
        "test":  "https://huggingface.co/datasets/iabufarha/ar_sarcasm/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
    },
}


# ── Download & cache ──────────────────────────────────────────────────────
def _load_parquet_raw(lang: str, split: str) -> pd.DataFrame:
    url        = PARQUET_URLS[lang][split]
    cache_path = os.path.join(CACHE_DIR, f"{lang}_{split}.parquet")
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)
    print(f"  Downloading {lang}/{split} ...", end=" ", flush=True)
    r = requests.get(url, timeout=120)
    if not r.ok:
        raise RequestsHTTPError(f"HTTP {r.status_code} for:\n  {url}")
    df = pd.read_parquet(BytesIO(r.content))
    df.to_parquet(cache_path)
    print(f"done  ({len(df)} rows, cols={list(df.columns)})")
    return df


# ── Normalise to (text, binary label) ────────────────────────────────────
def _normalise(df: pd.DataFrame, lang: str) -> pd.DataFrame:
    df = df.copy()

    # Arabic ar_sarcasm dataset: use 'sentiment' column (0=neg,1=neu,2=pos)
    if lang == "arabic" and "sentiment" in df.columns:
        df = df[["tweet", "sentiment"]].copy()
        df = df.rename(columns={"tweet": "text", "sentiment": "label"})
        df = df[df["label"] != 1].copy()          # drop neutral
        df["label"] = (df["label"] == 2).astype(int)
        df = df[["text", "label"]].dropna().reset_index(drop=True)
        unique = sorted(df["label"].unique().tolist())
        print(f"    [{lang}] raw labels (sentiment col): {unique}  (n={len(df)})")
        dist = df["label"].value_counts().sort_index().to_dict()
        print(f"    [{lang}] binary dist: {dist}")
        if len(df["label"].unique()) < 2:
            raise ValueError(f"[{lang}] Only one class after normalisation!")
        return df

    # text column
    for col in ["sentence", "text", "review", "review_body", "content",
                "tweet", "comment", "ar_tweet"]:
        if col in df.columns:
            df = df.rename(columns={col: "text"})
            break
    if "text" not in df.columns:
        raise ValueError(f"[{lang}] No text column found. Got: {list(df.columns)}")

    # label column
    for col in ["label", "stars", "sentiment", "class", "polarity",
                "rating", "dialect_label", "sarcasm_label"]:
        if col in df.columns:
            df = df.rename(columns={col: "label"})
            break
    if "label" not in df.columns:
        raise ValueError(f"[{lang}] No label column found. Got: {list(df.columns)}")

    df = df[["text", "label"]].dropna()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    unique = sorted(df["label"].unique().tolist())
    print(f"    [{lang}] raw labels: {unique}  (n={len(df)})")

    # Amazon 5-class (0-4 stars): drop neutral (2), map 0-1→neg, 3-4→pos
    if unique == [0, 1, 2, 3, 4]:
        df = df[df["label"] != 2].copy()
        df["label"] = (df["label"] >= 3).astype(int)

    # Arabic ar_sarcasm: has sentiment col (0=neg,1=neu,2=pos) — use that instead
    elif lang == "arabic" and "sentiment" in df.columns:
        df["label"] = df["sentiment"]
        df = df[df["label"] != 1].copy()   # drop neutral
        df["label"] = (df["label"] == 2).astype(int)

    # Generic 3-class [0,1,2]: drop middle, map 0→neg, 2→pos
    elif unique == [0, 1, 2]:
        df = df[df["label"] != 1].copy()
        df["label"] = (df["label"] == 2).astype(int)

    # Generic: [-1,1] → [0,1]
    elif unique == [-1, 1]:
        df["label"] = (df["label"] == 1).astype(int)

    # Generic: [1,2] → [0,1]
    elif unique == [1, 2]:
        df["label"] = (df["label"] == 2).astype(int)

    dist = df["label"].value_counts().sort_index().to_dict()
    print(f"    [{lang}] binary dist: {dist}")

    if len(df["label"].unique()) < 2:
        raise ValueError(f"[{lang}] Only one class after normalisation — check label mapping!")

    return df[["text", "label"]].reset_index(drop=True)


# ── Dataset wrapper ───────────────────────────────────────────────────────
class SentimentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def _tokenize(texts, labels, tokenizer_name: str) -> SentimentDataset:
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    enc = tok(texts, padding="max_length", truncation=True,
              max_length=MAX_SEQ_LEN, return_tensors=None)
    return SentimentDataset(enc, labels)


def _make_dataset(lang: str, split: str, max_samples: int, tokenizer_name: str):
    df = _normalise(_load_parquet_raw(lang, split), lang).head(max_samples)
    return _tokenize(df["text"].tolist(), df["label"].tolist(), tokenizer_name)


# ── Public loaders ────────────────────────────────────────────────────────
def get_train_loader(tokenizer_name: str):
    ds = _make_dataset(TRAIN_LANG, "train", MAX_SAMPLES_TRAIN, tokenizer_name)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)


def get_eval_loader(lang: str, tokenizer_name: str, max_samples: int = MAX_SAMPLES_EVAL):
    ds = _make_dataset(lang, "test", max_samples, tokenizer_name)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


def get_few_shot_loader(lang: str, tokenizer_name: str, k: int = FEW_SHOT_K):
    df  = _normalise(_load_parquet_raw(lang, "train"), lang)
    pos = df[df["label"] == 1]["text"].tolist()
    neg = df[df["label"] == 0]["text"].tolist()
    random.seed(SEED)
    half   = k // 2
    texts  = random.sample(pos, min(half, len(pos))) + \
             random.sample(neg, min(half, len(neg)))
    labels = [1] * min(half, len(pos)) + [0] * min(half, len(neg))
    ds = _tokenize(texts, labels, tokenizer_name)
    return DataLoader(ds, batch_size=min(16, k), shuffle=True, num_workers=0)