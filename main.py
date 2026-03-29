# main.py — Full pipeline orchestrator
#
# Usage:
#   python main.py                        # run everything
#   python main.py --phase train          # only train
#   python main.py --phase zero_shot
#   python main.py --phase embeddings
#   python main.py --phase few_shot
#   python main.py --phase lora
#   python main.py --phase xai
#   python main.py --models mbert         # only one model
#   python main.py --skip lora xai        # skip specific phases

import argparse
import json
import os
import torch
from transformers import AutoModelForSequenceClassification

from config import *
from train          import train_model
from evaluate       import zero_shot_eval, print_results_table
from embeddings     import run_embedding_analysis
from few_shot       import few_shot_finetune
from lora_finetune  import lora_finetune_lang, compare_full_vs_lora
from xai_analysis   import run_attention_analysis, run_shap_analysis


def load_model(model_key: str):
    """Load the best checkpoint for a given model key."""
    path = os.path.join(MODEL_SAVE_DIR, model_key)
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"No checkpoint found at {path}. Run --phase train first."
        )
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2)
    model.to(DEVICE)
    return model


def run_pipeline(phases: list, model_keys: list):
    all_zero_shot = {}

    for model_key in model_keys:
        model_name = MODELS[model_key]
        print(f"\n{'#'*60}")
        print(f"  MODEL: {model_key}  ({model_name})")
        print(f"{'#'*60}")

        # ── Phase 1: Train ─────────────────────────────────────────────────
        if "train" in phases:
            train_model(model_key)

        # ── Phase 2: Zero-shot eval ────────────────────────────────────────
        if "zero_shot" in phases:
            model = load_model(model_key)
            zs    = zero_shot_eval(model, model_key, model_name)
            all_zero_shot[f"{model_key}_zero_shot"] = zs

        # ── Phase 3: Embedding analysis ────────────────────────────────────
        if "embeddings" in phases:
            model = load_model(model_key)
            run_embedding_analysis(model, model_key, model_name)

        # ── Phase 4: Few-shot ──────────────────────────────────────────────
        if "few_shot" in phases:
            model = load_model(model_key)
            fs    = few_shot_finetune(model, model_key, model_name)
            # Add best k result to comparison table
            for lang in TARGET_LANGS:
                best_k   = max(fs[lang], key=lambda k: fs[lang][k]["f1"])
                key_str  = f"{model_key}_few_shot_{lang}"
                all_zero_shot[key_str] = {lang: fs[lang][best_k]}

        # ── Phase 5: LoRA ──────────────────────────────────────────────────
        if "lora" in phases:
            ckpt_path = os.path.join(MODEL_SAVE_DIR, model_key)
            zs_path   = os.path.join(RESULTS_DIR, f"{model_key}_zero_shot.json")
            lora_res  = lora_finetune_lang(ckpt_path, model_key, model_name)
            if os.path.exists(zs_path):
                with open(zs_path) as f:
                    zs_res = json.load(f)
                compare_full_vs_lora(zs_res, lora_res, model_key)
            all_zero_shot[f"{model_key}_lora"] = lora_res

        # ── Phase 6: XAI ──────────────────────────────────────────────────
        if "xai" in phases:
            model     = load_model(model_key)
            ckpt_path = os.path.join(MODEL_SAVE_DIR, model_key)
            run_attention_analysis(model, model_key, model_name)
            run_shap_analysis(ckpt_path, model_key, model_name)

    # ── Final comparison table ─────────────────────────────────────────────
    if all_zero_shot:
        print_results_table(all_zero_shot)
        with open(os.path.join(RESULTS_DIR, "final_comparison.json"), "w") as f:
            json.dump(all_zero_shot, f, indent=2)
        print(f"\nAll results saved to {RESULTS_DIR}/")


# ── CLI ────────────────────────────────────────────────────────────────────
ALL_PHASES  = ["train", "zero_shot", "embeddings", "few_shot", "lora", "xai"]
ALL_MODELS  = list(MODELS.keys())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-lingual sentiment transfer pipeline")
    parser.add_argument("--phase",  nargs="+", choices=ALL_PHASES, default=ALL_PHASES,
                        help="Which phases to run (default: all)")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS,
                        help="Which models to use (default: both)")
    parser.add_argument("--skip",   nargs="+", choices=ALL_PHASES, default=[],
                        help="Phases to skip")
    args = parser.parse_args()

    phases = [p for p in args.phase if p not in args.skip]
    print(f"\n  Phases  : {phases}")
    print(f"  Models  : {args.models}")
    print(f"  Device  : {DEVICE}")

    run_pipeline(phases, args.models)