"""
Goal 1 pilot: load Gemma-3-4B-IT in bf16, save neuron index map,
verify alpha=1.0 hook is bit-identical, report VRAM and tokens/sec.

Run on the pod:
    cd /workspace/dss-llm-research/teams/neural-nexus
    source .venv/bin/activate
    python src/pilot_gemma.py

Environment:
    HF_TOKEN     — HuggingFace token (gated model)
    HF_HOME      — cache dir (recommend /workspace/.cache/huggingface)
    CUDA_VISIBLE_DEVICES — optional GPU selection
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from model import (
    DTYPE,
    load_model_and_tokenizer,
    build_neuron_index_map,
    save_neuron_index_map,
    generate_greedy,
)
from suppression import verify_alpha_one_identity
from dss_common import seed_everything, log_run

SEED = 0
PROMPT = "What is the capital of France? Explain briefly."
MAX_NEW_TOKENS = 64


def main() -> None:
    seed_everything(SEED)
    model_name = os.getenv("MODEL_NAME", "google/gemma-3-4b-it")
    output_dir = Path(os.getenv("OUTPUT_DIR", "data/pilot"))
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[pilot] Loading {model_name} in {DTYPE} ...")
    t0 = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(model_name, dtype=DTYPE)
    load_time = time.perf_counter() - t0

    if torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        torch.cuda.reset_peak_memory_stats()
    else:
        peak_vram_mb = 0.0

    print(f"[pilot] Load time: {load_time:.1f}s")
    print(f"[pilot] Peak VRAM after load: {peak_vram_mb:.1f} MB")

    # --- Neuron index map ----------------------------------------------------
    config = model.config
    index_map = build_neuron_index_map(config)
    map_path = output_dir / "neuron_index_map.json"
    save_neuron_index_map(index_map, map_path)
    print(
        f"[pilot] Neuron map: {index_map['n_layers']} layers x "
        f"{index_map['n_neurons_per_layer']} neurons = "
        f"{index_map['total_neurons']} total (id={index_map['map_id']})"
    )

    # --- Smoke test: greedy generation ---------------------------------------
    print(f"[pilot] Greedy smoke test: '{PROMPT}'")
    t0 = time.perf_counter()
    response = generate_greedy(
        model, tokenizer, [{"role": "user", "content": PROMPT}], MAX_NEW_TOKENS
    )
    gen_time = time.perf_counter() - t0
    n_tokens = len(tokenizer.encode(response))
    tok_per_sec = n_tokens / gen_time if gen_time > 0 else 0.0

    print(f"[pilot] Response: {response[:200]}{'...' if len(response) > 200 else ''}")
    print(f"[pilot] Tokens: {n_tokens} | Time: {gen_time:.2f}s | " f"Tokens/sec: {tok_per_sec:.1f}")

    # --- Bit-identical verification (alpha=1.0) ------------------------------
    print("[pilot] Verifying alpha=1.0 identity ...")
    verify = verify_alpha_one_identity(
        model, tokenizer, prompt_text=PROMPT, max_new_tokens=MAX_NEW_TOKENS
    )
    print(f"[pilot] Identical tokens: {verify['identical_tokens']}")
    print(f"[pilot] Identical logits: {verify['identical_logits']}")
    print(f"[pilot] Max logit diff:   {verify['logits_max_diff']:.2e}")

    # --- Summary & log -------------------------------------------------------
    metrics = {
        "load_time_s": round(load_time, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "n_layers": index_map["n_layers"],
        "n_neurons_per_layer": index_map["n_neurons_per_layer"],
        "total_neurons": index_map["total_neurons"],
        "map_id": index_map["map_id"],
        "gen_time_s": round(gen_time, 2),
        "n_tokens": n_tokens,
        "tokens_per_sec": round(tok_per_sec, 1),
        "alpha1_identical_tokens": verify["identical_tokens"],
        "alpha1_identical_logits": verify["identical_logits"],
        "alpha1_max_logit_diff": verify["logits_max_diff"],
    }

    summary_path = output_dir / "pilot_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
    print(f"[pilot] Summary written to {summary_path}")

    log_run(
        results_dir=output_dir,
        name="pilot_gemma_goal1",
        config={"model": model_name, "dtype": str(DTYPE), "seed": SEED},
        metrics=metrics,
        notes="Goal 1 pilot: load, neuron map, alpha=1 identity",
    )

    # Fail loudly if identity check fails - Goal 1 is not done
    if not verify["identical_tokens"] or not verify["identical_logits"]:
        raise RuntimeError(
            "alpha=1.0 identity check FAILED. "
            "The scaling hook is not a no-op when it should be."
        )

    print("[pilot] Goal 1 complete.")


if __name__ == "__main__":
    main()
