"""Goal 2 pilot: identify H-Neurons by running the official H-Neurons scripts,
then exercise toggleable suppression on the identified set.

Run on the pod (the reference venv must exist for the official scripts):
    cd teams/neural-nexus && source .venv/bin/activate
    HNEURONS_REF=/root/refs/H-Neurons HREF_PYTHON=/root/venvs/href/bin/python \\
      python src/pilot_goal2.py --data-path <triviaqa.parquet>

Environment:
    HNEURONS_REF, HREF_PYTHON        official clone + reference venv python
    HF_TOKEN, HF_HOME                gated model
    OPENAI_API_KEY, OPENAI_BASE_URL  unless --skip-answer-tokens
"""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoConfig

from model import DTYPE, MODEL_NAME, generate_greedy, load_model_and_tokenizer
from hneurons import load_h_neurons, model_slug, parse_args as hneurons_parse_args, run_pipeline
from suppression import create_scaling_hooks_from_h_neurons, verify_alpha_one_identity
from dss_common import log_run, seed_everything

PROMPT = "What is the capital of France? Answer in one word."


def _greedy(model, tokenizer, prompt: str) -> str:
    return generate_greedy(model, tokenizer, [{"role": "user", "content": prompt}], 24)


def _args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Goal 2 pilot: official scripts + toggleable suppression.")
    p.add_argument("--model", default=MODEL_NAME)
    p.add_argument("--data-path", required=True, help="TriviaQA parquet for collect_responses.py")
    p.add_argument("--out-dir", default="data/hneurons")
    p.add_argument("--num-questions", type=int, default=300)
    p.add_argument("--sample-num", type=int, default=10)
    p.add_argument("--judge", choices=["rule", "llm"], default="rule")
    p.add_argument("--skip-answer-tokens", action="store_true")
    p.add_argument("--train-mode", choices=["1-vs-1", "3-vs-1"], default="3-vs-1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ref", default=None)
    p.add_argument("--href-python", default=None)
    return p.parse_args(argv)


def main() -> None:
    args = _args()
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hn_argv = [
        "--model", args.model, "--data-path", args.data_path, "--out-dir", str(out_dir),
        "--num-questions", str(args.num_questions), "--sample-num", str(args.sample_num),
        "--judge", args.judge, "--train-mode", args.train_mode, "--seed", str(args.seed),
    ]
    if args.skip_answer_tokens:
        hn_argv.append("--skip-answer-tokens")
    if args.ref:
        hn_argv += ["--ref", args.ref]
    if args.href_python:
        hn_argv += ["--href-python", args.href_python]

    metrics = run_pipeline(hneurons_parse_args(hn_argv))
    print(f"[pilot2] identification metrics: {metrics}")

    h_neurons = load_h_neurons(
        Path("h_neurons") / f"{model_slug(args.model)}.json",
        config=AutoConfig.from_pretrained(args.model),
    )
    print(
        f"[pilot2] loaded {h_neurons['n_selected']} H-Neurons "
        f"({h_neurons['fraction_selected'] * 100:.4f}% of neurons)"
    )

    model, tokenizer = load_model_and_tokenizer(args.model, dtype=DTYPE)
    baseline = _greedy(model, tokenizer, PROMPT)
    hook = create_scaling_hooks_from_h_neurons(model, h_neurons, alpha=1.0)
    at_alpha1 = _greedy(model, tokenizer, PROMPT)
    verify = verify_alpha_one_identity(model, tokenizer, prompt_text=PROMPT)

    hook.set_alpha(0.5)
    at_alpha05 = _greedy(model, tokenizer, PROMPT)
    hook.set_alpha(0.0)
    at_alpha0 = _greedy(model, tokenizer, PROMPT)
    hook.disable()
    disabled = _greedy(model, tokenizer, PROMPT)
    hook.enable()
    hook.remove()
    after_remove = _greedy(model, tokenizer, PROMPT)

    toggles = {
        "alpha1_identical_tokens": verify["identical_tokens"],
        "alpha1_identical_logits": verify["identical_logits"],
        "alpha1_equals_baseline_text": at_alpha1 == baseline,
        "disabled_equals_baseline_text": disabled == baseline,
        "removed_equals_baseline_text": after_remove == baseline,
        "alpha05_changed_output": at_alpha05 != baseline,
        "alpha0_changed_output": at_alpha0 != baseline,
    }
    print(f"[pilot2] toggle checks: {toggles}")
    print(f"[pilot2] alpha=0.5 response: {at_alpha05[:120]!r}")
    print(f"[pilot2] alpha=0.0 response: {at_alpha0[:120]!r}")

    log_run(
        results_dir=out_dir,
        name="goal2_pilot_suppression",
        config={"model": args.model, "alpha_probe": [1.0, 0.5, 0.0], "seed": args.seed},
        metrics={
            "n_h_neurons": h_neurons["n_selected"],
            "fraction_selected": h_neurons["fraction_selected"],
            "best_C": h_neurons["C"],
            "test_accuracy": metrics["test_accuracy"],
            **toggles,
        },
        notes="Goal 2 pilot: identify H-Neurons (official scripts) + toggleable suppression",
    )

    if not (verify["identical_tokens"] and verify["identical_logits"]):
        raise RuntimeError("alpha=1.0 is not a bit-identical no-op")
    if not (at_alpha1 == baseline and disabled == baseline and after_remove == baseline):
        raise RuntimeError("toggling suppression off does not restore the baseline output")

    print("[pilot2] Goal 2 pilot complete.")


if __name__ == "__main__":
    main()
