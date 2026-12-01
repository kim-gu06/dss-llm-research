"""H-Neuron identification for Gemma-3-4B-IT (Goal 2), wrapping the official
implementation.

Orchestrates the five scripts of thunlp/H-Neurons (Gao et al. 2025,
arXiv 2512.01797) in the reference clone, then adds the parts we own:

    collect_responses -> extract_answer_tokens -> sample_balanced_ids
    -> extract_activations -> [ours] train/val/test split, L1 classifier,
    C grid search, h_neurons.json

The official scripts run in the reference venv (vLLM + its own torch); the
classifier, C grid search and h_neurons.json run here in the team venv. The two
venvs are never mixed. See ``docs/DEVIATIONS.md`` for the parts we do not use
verbatim.

CLI:
    HNEURONS_REF=~/refs/H-Neurons HREF_PYTHON=~/venvs/href/bin/python \\
    python src/hneurons.py --data-path <triviaqa.parquet> --num-questions 300

Environment:
    HNEURONS_REF   path to the official clone        (default ~/refs/H-Neurons)
    HREF_PYTHON    python of the reference venv       (default ~/venvs/href/bin/python)
    HF_TOKEN, HF_HOME                                 for the gated model
    OPENAI_API_KEY, OPENAI_BASE_URL                   for answer-token extraction
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import string
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from transformers import AutoConfig

from model import build_neuron_index_map
from dss_common import log_run, seed_everything

DEFAULT_REF = os.getenv("HNEURONS_REF", "~/refs/H-Neurons")
DEFAULT_HREF_PYTHON = os.getenv("HREF_PYTHON", "~/venvs/href/bin/python")


def model_slug(model_name: str) -> str:
    """Filesystem-safe slug for a model id, e.g. ``google/gemma-3-4b-it`` -> ``gemma-3-4b-it``."""
    base = str(model_name).rstrip("/").split("/")[-1]
    return re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-") or "model"


def _read_json(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _run(cmd: Sequence[str], log_path: Path) -> None:
    """Run an official script, teeing stdout/stderr to ``log_path``; raise on failure."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)} -> {log_path}")


def _script(ref: Path, name: str) -> str:
    path = ref / "scripts" / name
    if not path.exists():
        raise FileNotFoundError(f"official script not found: {path} (set HNEURONS_REF)")
    return str(path)


def normalize_answer(s: str) -> str:
    """Lowercase, strip articles and punctuation (official rule-judge normaliser)."""
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def handle_punc(text: str) -> str:
        exclude = set(string.punctuation + "\u2018\u2019\u00b4`")
        return "".join(ch if ch not in exclude else " " for ch in text)

    if not s:
        return ""
    return white_space_fix(remove_articles(handle_punc(str(s).lower().replace("_", " ")))).strip()


def rule_judge(response: str, norm_gts: Sequence[str]) -> str:
    """Return ``"true"`` if any normalised alias is contained in the response."""
    res = normalize_answer(response)
    return "true" if any(gt and gt in res for gt in norm_gts) else "false"


def load_triviaqa(
    data_path: str | Path | None, split: str = "train", limit: int | None = None
) -> list[dict[str, Any]]:
    """Load TriviaQA questions with answer aliases (parquet file or HF dataset)."""
    from datasets import load_dataset

    if data_path and Path(data_path).exists():
        ds = load_dataset("parquet", data_files=str(data_path), split="train")
    else:
        ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split)
    items: list[dict[str, Any]] = []
    for row in ds:
        question = row.get("question")
        answer = row.get("answer") or {}
        aliases: list[str] = []
        for key in ("aliases", "normalized_aliases"):
            val = answer.get(key) if isinstance(answer, dict) else None
            if val:
                aliases += list(val) if isinstance(val, (list, tuple)) else [str(val)]
        if question and aliases:
            items.append({"question": question, "aliases": sorted(set(aliases))})
        if limit and len(items) >= limit:
            break
    return items


def triviaqa_accuracy(
    model: Any, tokenizer: Any, items: Sequence[dict[str, Any]],
    h_neurons: dict[str, Any], alpha: float, max_new_tokens: int = 50,
) -> float:
    """TriviaQA accuracy with H-Neurons suppressed at ``alpha`` (paper's second term)."""
    from model import generate_greedy
    from suppression import create_scaling_hooks_from_h_neurons

    if not items:
        return 0.0
    hook = create_scaling_hooks_from_h_neurons(model, h_neurons, alpha=alpha)
    try:
        correct = 0
        for it in items:
            msgs = [{"role": "user", "content": it["question"].strip()
                     + " Respond with the answer only, without any explanation."}]
            out = generate_greedy(model, tokenizer, msgs, max_new_tokens)
            if rule_judge(out, [normalize_answer(a) for a in it["aliases"]]) == "true":
                correct += 1
        return correct / len(items)
    finally:
        hook.remove()


def _synthesize_answer_tokens(cons_path: Path, out_path: Path) -> None:
    """Build ``answer_tokens.jsonl`` with empty answer tokens (whole-output mode)."""
    with open(out_path, "w", encoding="utf-8") as out:
        for rec in _read_jsonl(cons_path):
            qid = list(rec.keys())[0]
            c = rec[qid]
            judges = c["judges"]
            if len(set(judges)) != 1 or judges[0] not in ("true", "false"):
                continue
            response = max(set(c["responses"]), key=c["responses"].count)
            out.write(
                json.dumps(
                    {qid: {"question": c["question"], "response": response,
                           "tokenized_response": [], "answer_tokens": [], "judge": judges[0]}},
                    ensure_ascii=False,
                )
                + "\n"
            )


def collect_cmd(
    href_py: str, ref: Path, model: str, data_path: str, out: Path, sample_num: int,
    max_samples: Optional[int], judge: str, judge_model: str, api_key: Optional[str], base_url: str,
    gpu_util: float = 0.9,
) -> list[str]:
    cmd = [
        href_py, _script(ref, "collect_responses.py"),
        "--model_path", model, "--data_path", data_path, "--output_path", str(out),
        "--sample_num", str(sample_num), "--judge_type", judge,
        "--gpu_util", str(gpu_util),
    ]
    if max_samples:
        cmd += ["--max_samples", str(max_samples)]
    if judge == "llm":
        cmd += ["--api_key", api_key or "", "--base_url", base_url, "--judge_model", judge_model]
    return cmd


def answer_tokens_cmd(
    href_py: str, ref: Path, model: str, cons: Path, out: Path,
    api_key: Optional[str], base_url: str, llm_model: str,
) -> list[str]:
    return [
        href_py, _script(ref, "extract_answer_tokens.py"),
        "--input_path", str(cons), "--output_path", str(out),
        "--tokenizer_path", model, "--api_key", api_key or "", "--base_url", base_url,
        "--llm_model", llm_model,
    ]


def balanced_cmd(
    href_py: str, ref: Path, tokens: Path, out: Path, num_samples: int, seed: int
) -> list[str]:
    return [
        href_py, _script(ref, "sample_balanced_ids.py"),
        "--input_path", str(tokens), "--output_path", str(out),
        "--num_samples", str(num_samples), "--seed", str(seed),
    ]


def activations_cmd(
    href_py: str, ref: Path, model: str, tokens: Path, ids: Path, root: Path,
    locations: Sequence[str], method: str,
) -> list[str]:
    return [
        href_py, _script(ref, "extract_activations.py"),
        "--model_path", model, "--input_path", str(tokens),
        "--train_ids_path", str(ids), "--output_root", str(root),
        "--locations", *locations, "--method", method, "--use_mag", "--use_abs",
    ]


def run_collect(
    ref: Path, href_py: str, model: str, data_path: str, out_dir: Path,
    sample_num: int, max_samples: Optional[int], judge: str, judge_model: str,
    api_key: Optional[str], base_url: str, gpu_util: float, force: bool,
) -> Path:
    out = out_dir / "consistency_samples.jsonl"
    if out.exists() and not force:
        return out
    if judge == "llm" and not api_key:
        raise SystemExit("OPENAI_API_KEY required for --judge llm")
    _run(
        collect_cmd(href_py, ref, model, data_path, out, sample_num, max_samples,
                    judge, judge_model, api_key, base_url, gpu_util),
        out_dir / "logs" / "01_collect.log",
    )
    return out


def run_answer_tokens(
    ref: Path, href_py: str, model: str, cons_path: Path, out_dir: Path,
    api_key: Optional[str], base_url: str, llm_model: str, skip: bool, force: bool,
) -> tuple[Path, list[str]]:
    out = out_dir / "answer_tokens.jsonl"
    if skip:
        if not out.exists() or force:
            _synthesize_answer_tokens(cons_path, out)
        return out, ["output"]
    if out.exists() and not force:
        return out, ["answer_tokens", "all_except_answer_tokens"]
    if not api_key:
        raise SystemExit("OPENAI_API_KEY required for answer-token extraction (or pass --skip-answer-tokens)")
    _run(
        answer_tokens_cmd(href_py, ref, model, cons_path, out, api_key, base_url, llm_model),
        out_dir / "logs" / "02_answer_tokens.log",
    )
    return out, ["answer_tokens", "all_except_answer_tokens"]


def run_balanced(
    ref: Path, href_py: str, tokens_path: Path, out_dir: Path,
    num_samples: int, seed: int, force: bool,
) -> Path:
    out = out_dir / "train_qids.json"
    if out.exists() and not force:
        return out
    _run(
        balanced_cmd(href_py, ref, tokens_path, out, num_samples, seed),
        out_dir / "logs" / "03_balanced.log",
    )
    return out


def run_activations(
    ref: Path, href_py: str, model: str, tokens_path: Path, ids_path: Path,
    out_dir: Path, locations: Sequence[str], method: str, force: bool,
) -> Path:
    root = out_dir / "activations"
    if root.exists() and not force:
        return root
    _run(
        activations_cmd(href_py, ref, model, tokens_path, ids_path, root, locations, method),
        out_dir / "logs" / "04_activations.log",
    )
    return root


def make_train_val_test_split(
    id_map: dict[str, list[str]], seed: int, val_frac: float = 0.15, test_frac: float = 0.15
) -> dict[str, dict[str, list[str]]]:
    """Split each class's balanced ids into disjoint train/val/test qid sets."""
    rng = random.Random(seed)
    out: dict[str, dict[str, list[str]]] = {"train": {}, "val": {}, "test": {}}
    for cls in ("t", "f"):
        ids = list(id_map[cls])
        rng.shuffle(ids)
        n = len(ids)
        n_test = int(n * test_frac)
        n_val = int(n * val_frac)
        out["test"][cls] = ids[:n_test]
        out["val"][cls] = ids[n_test : n_test + n_val]
        out["train"][cls] = ids[n_test + n_val :]
    return out


def load_activations(dir_: Path, ids: Sequence[str]) -> Optional[np.ndarray]:
    rows = [np.load(dir_ / f"act_{q}.npy").reshape(-1) for q in ids if (dir_ / f"act_{q}.npy").exists()]
    return np.stack(rows) if rows else None


def build_dataset(
    split: dict[str, list[str]], ans_dir: Path, other_dir: Optional[Path], mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble ``(X, y)`` from official .npy activations; false answers are label 1."""
    X: list[np.ndarray] = []
    y: list[np.ndarray] = []
    for ids, label in ((split["f"], 1), (split["t"], 0)):
        block = load_activations(ans_dir, ids)
        if block is not None:
            X.append(block)
            y.append(np.full(len(block), label))
    if mode == "3-vs-1":
        if other_dir is None:
            raise ValueError("other_dir required for 3-vs-1")
        for ids in (split["t"], split["f"]):
            block = load_activations(other_dir, ids)
            if block is not None:
                X.append(block)
                y.append(np.zeros(len(block), dtype=int))
    return np.concatenate(X), np.concatenate(y)


def train_l1(X: np.ndarray, y: np.ndarray, C: float, solver: str = "liblinear") -> Any:
    import sklearn
    from sklearn.linear_model import LogisticRegression

    kwargs = {"C": C, "solver": solver, "max_iter": 2000, "random_state": 42}
    major, minor = (int(part) for part in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        clf = LogisticRegression(l1_ratio=1.0, **kwargs)
    else:
        clf = LogisticRegression(penalty="l1", **kwargs)
    return clf.fit(X, y)


def evaluate(clf: Any, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, roc_auc_score

    out = {"accuracy": float(accuracy_score(y, clf.predict(X)))}
    if len(set(y.tolist())) > 1:
        out["auroc"] = float(roc_auc_score(y, clf.predict_proba(X)[:, 1]))
    return out


def select_flat_indices(clf: Any) -> np.ndarray:
    """H-Neurons are the neurons with positive L1 weights."""
    return np.where(clf.coef_[0] > 0)[0]


def grid_search_C(
    train: dict[str, list[str]], val: dict[str, list[str]],
    ans_dir: Path, other_dir: Optional[Path], mode: str, C_values: Sequence[float],
    val_scorer: Any = None,
) -> tuple[float, list[dict[str, float]]]:
    """Pick C by ``val_accuracy`` plus an optional ``val_scorer(clf, C)`` term
    (the paper's TriviaQA-accuracy-under-suppression); returns ``(best_C, table)``."""
    Xtr, ytr = build_dataset(train, ans_dir, other_dir, mode)
    Xva, yva = build_dataset(val, ans_dir, other_dir, mode)
    table: list[dict[str, float]] = []
    best_C, best_score = float(C_values[0]), -1.0
    for C in C_values:
        clf = train_l1(Xtr, ytr, C)
        acc = evaluate(clf, Xva, yva)["accuracy"]
        n_sel = int((clf.coef_[0] > 0).sum())
        extra = float(val_scorer(clf, C)) if val_scorer else 0.0
        table.append({"C": float(C), "val_accuracy": acc, "n_selected": n_sel,
                      "suppression_accuracy": extra, "score": acc + extra})
        if acc + extra > best_score:
            best_score, best_C = acc + extra, float(C)
    return best_C, table


def selection_stability(
    train: dict[str, list[str]], ans_dir: Path, other_dir: Optional[Path],
    mode: str, C: float, n_resamples: int = 3, seed: int = 0,
) -> dict[str, float]:
    """Retrain on bootstrap resamples and report mean pairwise Jaccard overlap."""
    X, y = build_dataset(train, ans_dir, other_dir, mode)
    rng = np.random.default_rng(seed)
    sets: list[set[int]] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y), size=len(y))
        sets.append(set(select_flat_indices(train_l1(X[idx], y[idx], C)).tolist()))
    overlaps = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            overlaps.append(len(sets[i] & sets[j]) / len(union) if union else 1.0)
    return {"mean_jaccard": float(np.mean(overlaps)) if overlaps else 1.0}


def build_h_neurons(
    clf: Any, index_map: dict[str, Any], revision: Optional[str],
    C: float, mode: str, metrics: dict[str, Any], seed: int,
) -> dict[str, Any]:
    flat = select_flat_indices(clf)
    weights = clf.coef_[0]
    return {
        "model": index_map.get("model"),
        "model_revision": revision,
        "map_id": index_map["map_id"],
        "n_layers": index_map["n_layers"],
        "n_neurons_per_layer": index_map["n_neurons_per_layer"],
        "total_neurons": index_map["total_neurons"],
        "flat_indices": [int(i) for i in flat],
        "weights": [float(weights[i]) for i in flat],
        "C": float(C),
        "penalty": "l1",
        "train_mode": mode,
        "n_selected": int(len(flat)),
        "fraction_selected": float(len(flat) / index_map["total_neurons"]),
        "seed": seed,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
    }


def save_h_neurons(h_neurons: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(h_neurons, f, indent=2)


def load_h_neurons(path: str | Path, config: Any | None = None) -> dict[str, Any]:
    """Load ``h_neurons.json``; if ``config`` is given, assert the map matches."""
    with open(path, encoding="utf-8") as f:
        h = json.load(f)
    if config is not None:
        current = build_neuron_index_map(config)
        if current["map_id"] != h["map_id"]:
            raise ValueError(
                f"h_neurons.json map mismatch: file {h['map_id']} vs model {current['map_id']}"
            )
    return h


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(args.seed)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = Path(os.path.expanduser(args.ref)).resolve()
    href_py = os.path.expanduser(args.href_python)
    data_path = str(Path(args.data_path).resolve())
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    if not (ref / "scripts").exists():
        raise SystemExit(f"HNEURONS_REF does not look like the official clone: {ref}")
    t0 = time.perf_counter()

    config = AutoConfig.from_pretrained(args.model)
    index_map = build_neuron_index_map(config)
    index_map["model"] = args.model
    (out_dir / "neuron_index_map.json").write_text(
        json.dumps(index_map, indent=2), encoding="utf-8"
    )
    revision = getattr(config, "_commit_hash", None)
    print(f"[hneurons] ref={ref}; map_id={index_map['map_id']}")

    slug = model_slug(args.model)
    h_path = out_dir / "h_neurons.json"
    registry_path = Path(args.registry_dir) / f"{slug}.json"

    if not args.force:
        for src in (registry_path, h_path):
            if src.exists():
                cached = load_h_neurons(src)
                if (cached.get("map_id") == index_map["map_id"]
                        and cached.get("model_revision") == revision):
                    print(
                        f"[hneurons] reusing {src}: {cached['n_selected']} H-Neurons, "
                        f"C={cached['C']}, map_id={cached['map_id']}"
                    )
                    log_run(
                        results_dir=out_dir, name="goal2_identify_hneurons_official",
                        config={"model": args.model, "backend": "official", "reused": True},
                        metrics={"n_h_neurons": cached["n_selected"],
                                 "fraction_selected": cached["fraction_selected"],
                                 "best_C": cached["C"], "map_id": cached["map_id"]},
                        notes=f"reused {src} (deterministic identification)",
                    )
                    return {
                        "n_h_neurons": cached["n_selected"],
                        "fraction_selected": cached["fraction_selected"],
                        "best_C": cached["C"],
                        "test_accuracy": cached.get("metrics", {}).get("test", {}).get("accuracy"),
                        "map_id": cached["map_id"],
                        "reused": True,
                    }
        if registry_path.exists() or h_path.exists():
            print("[hneurons] existing h_neurons.json does not match this model; recomputing")

    cons = run_collect(
        ref, href_py, args.model, data_path, out_dir, args.sample_num,
        args.num_questions, args.judge, args.judge_model, api_key, base_url, args.gpu_util, args.force,
    )
    tokens, locations = run_answer_tokens(
        ref, href_py, args.model, cons, out_dir, api_key, base_url,
        args.judge_model, args.skip_answer_tokens, args.force,
    )
    all_ids = run_balanced(ref, href_py, tokens, out_dir, args.num_per_class, args.seed, args.force)
    acts_root = run_activations(
        ref, href_py, args.model, tokens, all_ids, out_dir, locations, args.method, args.force
    )

    id_map = _read_json(all_ids)
    split = make_train_val_test_split(id_map, args.seed)
    mode = args.train_mode
    ans_dir = acts_root / locations[0]
    other_dir = acts_root / "all_except_answer_tokens" if len(locations) > 1 else None
    if mode == "3-vs-1" and other_dir is None:
        print("[hneurons] no 'all_except_answer_tokens' region; using 1-vs-1")
        mode = "1-vs-1"

    scorer = None
    if args.c_select == "paper":
        from model import DTYPE, load_model_and_tokenizer

        eval_items = load_triviaqa(data_path, limit=args.eval_questions)
        eval_model, eval_tokenizer = load_model_and_tokenizer(args.model, dtype=DTYPE)

        def scorer(clf: Any, C: float) -> float:
            h = {"flat_indices": [int(i) for i in select_flat_indices(clf)],
                 "n_neurons_per_layer": index_map["n_neurons_per_layer"]}
            return triviaqa_accuracy(eval_model, eval_tokenizer, eval_items, h, args.suppress_alpha)

    best_C, table = grid_search_C(
        split["train"], split["val"], ans_dir, other_dir, mode, args.C_values, scorer
    )
    print(f"[hneurons] best C={best_C} (grid: {table})")

    Xtr, ytr = build_dataset(split["train"], ans_dir, other_dir, mode)
    Xva, yva = build_dataset(split["val"], ans_dir, other_dir, mode)
    Xte, yte = build_dataset(split["test"], ans_dir, other_dir, mode)
    clf = train_l1(np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva]), best_C)
    test_metrics = evaluate(clf, Xte, yte)
    stability = selection_stability(split["train"], ans_dir, other_dir, mode, best_C)

    h_neurons = build_h_neurons(
        clf, index_map, revision, best_C, mode,
        metrics={
            "test": test_metrics,
            "grid": table,
            "n_true_ids": len(id_map["t"]),
            "n_false_ids": len(id_map["f"]),
            "stability": stability,
        },
        seed=args.seed,
    )
    save_h_neurons(h_neurons, h_path)
    save_h_neurons(h_neurons, registry_path)
    print(f"[hneurons] wrote {h_path} and {registry_path}")
    frac = h_neurons["fraction_selected"]
    print(
        f"[hneurons] selected {h_neurons['n_selected']} H-Neurons "
        f"({frac * 100:.4f}% of {index_map['total_neurons']}); test acc={test_metrics['accuracy']:.4f}"
    )
    if frac > 0.001:
        print(f"[hneurons] WARNING: {frac * 100:.4f}% selected exceeds the paper's ~0.1% budget")

    metrics = {
        "n_true_ids": len(id_map["t"]),
        "n_false_ids": len(id_map["f"]),
        "n_h_neurons": h_neurons["n_selected"],
        "fraction_selected": frac,
        "best_C": best_C,
        "c_select": args.c_select,
        "grid": table,
        "test_accuracy": test_metrics["accuracy"],
        "map_id": index_map["map_id"],
        "reused": False,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    log_run(
        results_dir=out_dir,
        name="goal2_identify_hneurons_official",
        config={"model": args.model, "backend": "official", "judge": args.judge,
                "train_mode": mode, "seed": args.seed},
        metrics=metrics,
        notes="Goal 2 identification via the official H-Neurons scripts",
    )
    return metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="H-Neuron identification wrapping thunlp/H-Neurons.")
    p.add_argument("--model", default="google/gemma-3-4b-it")
    p.add_argument("--data-path", required=True, help="TriviaQA parquet for collect_responses.py")
    p.add_argument("--out-dir", default="data/hneurons")
    p.add_argument("--registry-dir", default="h_neurons",
                   help="committed per-model dir for the identified H-Neurons")
    p.add_argument("--ref", default=DEFAULT_REF, help="official clone path (env HNEURONS_REF)")
    p.add_argument("--href-python", default=DEFAULT_HREF_PYTHON, help="reference venv python (env HREF_PYTHON)")
    p.add_argument("--num-questions", type=int, default=None, help="max questions (--max_samples)")
    p.add_argument("--gpu-util", type=float, default=0.9, help="vLLM GPU memory utilization (KV cache)")
    p.add_argument("--sample-num", type=int, default=10)
    p.add_argument("--judge", choices=["rule", "llm"], default="rule")
    p.add_argument("--judge-model", default="gpt-4o")
    p.add_argument("--skip-answer-tokens", action="store_true", help="whole-output mode (no OpenAI)")
    p.add_argument("--num-per-class", type=int, default=1000)
    p.add_argument("--method", choices=["mean", "max"], default="mean")
    p.add_argument("--train-mode", choices=["1-vs-1", "3-vs-1"], default="3-vs-1")
    p.add_argument("--C-values", nargs="+", type=float, default=[0.01, 0.03, 0.1, 0.3, 1.0])
    p.add_argument("--c-select", choices=["acc", "paper"], default="acc",
                   help="'paper' adds TriviaQA accuracy under suppression to the C score")
    p.add_argument("--suppress-alpha", type=float, default=0.0)
    p.add_argument("--eval-questions", type=int, default=200, help="TriviaQA eval size for --c-select paper")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="re-run stages whose outputs exist")
    return p.parse_args(argv)


def main() -> None:
    run_pipeline(parse_args())


if __name__ == "__main__":
    main()
