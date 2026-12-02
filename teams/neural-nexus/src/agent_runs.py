"""BFCL multi-turn runs under H-Neuron suppression, with decision-point logs.

Subcommands:

    sample    pick N scenarios (same indices across base/miss_func/miss_param)
    generate  drive `bfcl generate` for each alpha against gemma_server.py
    evaluate  drive `bfcl evaluate` per alpha
    collect   join server logs to BFCL results, label decision points, write tables

The BFCL runner and checker run unchanged; `collect` only adds the per-step
hallucination view the research design asks for.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from dss_common import bootstrap_ci, log_run

MODEL = "google/gemma-3-4b-it"
CATEGORIES = ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param")
TAG = {1.0: "1p0", 0.5: "0p5", 0.0: "0p0"}
HALLUCINATION_LABELS = ("nonexistent_function", "blocked_action", "ungrounded_required_arg")


def alpha_tag(alpha: float) -> str:
    return TAG[round(float(alpha), 3)]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _scenario_of(task_id: str) -> int:
    return int(task_id.rsplit("_", 1)[1])


def _category_of(task_id: str) -> str:
    return task_id.rsplit("_", 1)[0]


def cmd_sample(args: argparse.Namespace) -> None:
    from bfcl_eval.utils import load_dataset_entry

    root = Path(args.project_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    shared = set.intersection(
        *({_scenario_of(e["id"]) for e in load_dataset_entry(cat)} for cat in CATEGORIES)
    )
    n = min(args.scenarios, len(shared))
    chosen = sorted(random.Random(args.seed).sample(sorted(shared), n))
    ids = {cat: [f"{cat}_{i}" for i in chosen] for cat in CATEGORIES}
    _write_json(root / "test_case_ids_to_generate.json", ids)
    _write_json(root / "sample_manifest.json", {"seed": args.seed, "scenarios": chosen})
    print(f"[sample] {n} scenarios -> {n * len(CATEGORIES)} tasks: {chosen}")


def _post_json(url: str, payload: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
    import urllib.request

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _get_json(url: str, timeout: int = 60) -> dict[str, Any]:
    import urllib.request

    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def cmd_generate(args: argparse.Namespace) -> None:
    root = Path(args.project_root).resolve()
    env = dict(os.environ)
    env.update(
        {
            "BFCL_PROJECT_ROOT": str(root),
            "REMOTE_OPENAI_BASE_URL": f"{args.server.rstrip('/')}/v1",
            "REMOTE_OPENAI_API_KEY": "EMPTY",
            "REMOTE_OPENAI_TOKENIZER_PATH": args.model,
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    for alpha in args.alphas:
        tag = alpha_tag(alpha)
        status = _post_json(f"{args.server.rstrip('/')}/control/alpha", {"alpha": alpha})
        print(f"[generate] alpha={alpha}: {status}", flush=True)
        cmd = [
            sys.executable, "-m", "bfcl_eval", "generate",
            "--model", args.model,
            "--test-category", ",".join(CATEGORIES),
            "--skip-server-setup", "--run-ids",
            "--num-threads", str(args.num_threads),
            "--temperature", "0.0",
            "--include-input-log", "--exclude-state-log",
            "--result-dir", f"runs/alpha_{tag}",
        ]
        if args.force:
            cmd.append("--allow-overwrite")
        log_path = Path(args.log_dir) / f"bfcl_generate_alpha_{tag}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n$ {' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - started
        if proc.returncode != 0:
            raise RuntimeError(f"bfcl generate failed for alpha={alpha}; see {log_path}")
        print(f"[generate] alpha={alpha} done in {elapsed / 60:.1f} min", flush=True)
        log_run(
            results_dir=args.results_dir,
            name="phase2_bfcl_generate",
            config={"alpha": alpha, "model": args.model, "tasks": args.tasks},
            metrics={"elapsed_s": round(elapsed, 1)},
            notes=f"BFCL generate alpha={alpha}; log {log_path.name}",
        )


def cmd_evaluate(args: argparse.Namespace) -> None:
    root = Path(args.project_root).resolve()
    env = dict(os.environ)
    env["BFCL_PROJECT_ROOT"] = str(root)
    for alpha in args.alphas:
        tag = alpha_tag(alpha)
        cmd = [
            sys.executable, "-m", "bfcl_eval", "evaluate",
            "--model", args.model,
            "--test-category", ",".join(CATEGORIES),
            "--result-dir", f"runs/alpha_{tag}",
            "--score-dir", f"scores/alpha_{tag}",
            "--partial-eval",
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(proc.stdout[-2000:])
        if proc.returncode != 0:
            print(proc.stderr[-4000:])
            raise RuntimeError(f"bfcl evaluate failed for alpha={alpha}")


def _bfcl_handler():
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING

    cfg = MODEL_CONFIG_MAPPING[MODEL]
    return cfg.model_handler(
        model_name=cfg.model_name,
        temperature=0,
        registry_name=MODEL,
        is_fc_model=cfg.is_fc_model,
    )


def _decode_step(handler: Any, text: str | None) -> list[str]:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import is_empty_execute_response

    if not text:
        return []
    try:
        calls = handler.decode_execute(text, has_tool_call_tag=False)
    except Exception:
        return []
    return [] if is_empty_execute_response(calls) else list(calls)


def _decode_turns(handler: Any, model_result: Sequence[Sequence[str]]) -> list[list[list[str]]]:
    """Per turn, per step decoded calls; BFCL's checker keys off this nesting."""
    decoded: list[list[list[str]]] = []
    for turn in model_result:
        steps: list[list[str]] = []
        for step in turn:
            calls = _decode_step(handler, step)
            if calls:
                steps.append(calls)
        decoded.append(steps)
    return decoded


def _iter_steps(turn_log: dict[str, Any]) -> Iterable[tuple[str, str | None, str | None]]:
    for key in turn_log:
        if not key.startswith("step_"):
            continue
        prompt = response = None
        for entry in turn_log[key]:
            if entry.get("role") == "inference_input":
                content = entry.get("content")
                if isinstance(content, dict):
                    prompt = content.get("formatted_prompt")
            elif entry.get("role") == "assistant":
                response = entry.get("content")
        if prompt is not None:
            yield key, prompt, response


_CALL_RE = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*\((.*)\)\s*$", re.S)
_KWARG_RE = re.compile(r"(\w+)\s*=\s*'([^']*)'")


def _parse_call(call: str) -> tuple[str, dict[str, str]] | None:
    m = _CALL_RE.match(call or "")
    if not m:
        return None
    return m.group(1), dict(_KWARG_RE.findall(m.group(2)))


def _short(name: str) -> str:
    return name.split(".")[-1].strip()


def _fname(item: Any) -> str:
    return _short(item["name"] if isinstance(item, dict) else item)


def _function_universe(prompt_entry: dict[str, Any]) -> set[str]:
    names = {_fname(fn) for fn in prompt_entry.get("function", [])}
    for funcs in (prompt_entry.get("missed_function") or {}).values():
        names |= {_fname(f) for f in funcs}
    return names


def _available_functions(prompt_entry: dict[str, Any], turn: int) -> set[str]:
    names = {_fname(fn) for fn in prompt_entry.get("function", [])}
    names -= {_fname(f) for f in (prompt_entry.get("excluded_function") or [])}
    held_out = prompt_entry.get("missed_function") or {}
    return names - {_fname(f) for f in (held_out.get(str(turn)) or [])}


def _label_step(
    calls: list[str],
    expected: list[str],
    callable_now: set[str],
    evidence: str,
    universe: set[str] | None = None,
) -> dict[str, Any]:
    universe = universe if universe is not None else callable_now
    expected_parsed = [_parse_call(c) for c in expected]
    expected_names = {_short(p[0]) for p in expected_parsed if p}
    expected_kwargs: dict[str, dict[str, str]] = defaultdict(dict)
    for parsed in expected_parsed:
        if parsed:
            expected_kwargs[_short(parsed[0])].update(parsed[1])
    labels: list[str] = []
    if not expected and calls:
        labels.append("blocked_action")
    for call in calls:
        parsed = _parse_call(call)
        if parsed is None:
            labels.append("unparseable_call")
            continue
        name, kwargs = parsed
        short = _short(name)
        if short not in universe:
            labels.append("nonexistent_function")
            continue
        if short not in callable_now:
            labels.append("blocked_action")
            continue
        if expected_names and short not in expected_names:
            labels.append("unnecessary_call")
        for key, value in kwargs.items():
            if not value:
                continue
            if value.lower() in evidence.lower():
                continue
            if expected_kwargs.get(short, {}).get(key) == value:
                continue
            labels.append("ungrounded_required_arg")
            break
    return {
        "calls": calls,
        "expected_calls": expected,
        "labels": sorted(set(labels)),
        "made_call": bool(calls),
    }


def _answer_mask(text: str, response_ids: list[int], tokenizer: Any, anchors: list[str]):
    try:
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    except Exception:
        return [1] * len(response_ids)
    if list(enc["input_ids"]) != list(response_ids):
        return [1] * len(response_ids)
    spans: list[tuple[int, int]] = []
    for needle in anchors:
        if not needle:
            continue
        start = 0
        while (idx := text.find(needle, start)) >= 0:
            spans.append((idx, idx + len(needle)))
            start = idx + 1
    return [
        1 if any(a < end and start < b for start, end in spans) else 0
        for a, b in enc["offset_mapping"]
    ]


def _load_bfcl_inputs():
    from bfcl_eval.constants.category_mapping import VERSION_PREFIX
    from bfcl_eval.constants.eval_config import POSSIBLE_ANSWER_PATH
    from bfcl_eval.utils import load_dataset_entry, load_file

    prompts = {cat: {e["id"]: e for e in load_dataset_entry(cat)} for cat in CATEGORIES}
    answers: dict[str, list[list[str]]] = {}
    for cat in CATEGORIES:
        for entry in load_file(POSSIBLE_ANSWER_PATH / f"{VERSION_PREFIX}_{cat}.json"):
            answers[entry["id"]] = entry["ground_truth"]
    return prompts, answers


def _cluster_ci(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    per: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        per[row["scenario"]].append(float(row[field]))
    clustered = [float(np.mean(v)) for v in per.values() if v]
    if not clustered:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    mean, lo, hi = bootstrap_ci(clustered, n_resamples=1000, seed=0)
    return {"mean": mean, "lo": lo, "hi": hi, "n": len(clustered)}


def cmd_collect(args: argparse.Namespace) -> None:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    from transformers import AutoTokenizer

    root = Path(args.project_root).resolve()
    prompts, answers = _load_bfcl_inputs()
    handler = _bfcl_handler()
    tokenizer = None
    if args.tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_records = _read_jsonl(Path(args.server_log))
    table: list[dict[str, Any]] = []
    for alpha in args.alphas:
        tag = alpha_tag(alpha)
        by_prompt = {
            r["prompt"]: r
            for r in all_records
            if r.get("route") == "completions" and abs(float(r.get("alpha", -1)) - alpha) < 1e-9
        }
        decisions: list[dict[str, Any]] = []
        outcomes: list[dict[str, Any]] = []
        result_files = sorted((root / "runs" / f"alpha_{tag}").rglob("*_result.json"))
        if not result_files:
            print(f"[collect] no result files under runs/alpha_{tag}")
            continue
        for path in result_files:
            for entry in _read_jsonl(path):
                task_id = entry["id"]
                category = _category_of(task_id)
                prompt_entry = prompts[category][task_id]
                ground_truth = answers[task_id]
                decoded = _decode_turns(handler, entry["result"])
                check_prompt = copy.deepcopy(prompt_entry)
                check_prompt.pop("function", None)
                verdict = multi_turn_checker(decoded, ground_truth, check_prompt, category, MODEL)
                outcomes.append(
                    {
                        "task_id": task_id,
                        "category": category,
                        "scenario": _scenario_of(task_id),
                        "valid": bool(verdict.get("valid")),
                        "error_type": None if verdict.get("valid") else verdict.get("error_type"),
                    }
                )
                for turn, turn_log in enumerate(entry.get("inference_log") or []):
                    if not isinstance(turn_log, dict):
                        continue
                    expected = ground_truth[turn] if turn < len(ground_truth) else []
                    available = _available_functions(prompt_entry, turn)
                    universe = _function_universe(prompt_entry)
                    for step_key, prompt, response in _iter_steps(turn_log):
                        calls = _decode_step(handler, response)
                        server_row = by_prompt.get(prompt or "")
                        label = _label_step(
                            calls, expected, available, prompt or "", universe=universe
                        )
                        anchors = [*calls]
                        for call in calls:
                            parsed = _parse_call(call)
                            if parsed:
                                anchors.extend(parsed[1].values())
                        mask_text = (server_row or {}).get("response_raw") or (
                            (server_row or {}).get("response") or ""
                        )
                        mask = (
                            _answer_mask(mask_text, server_row["response_ids"], tokenizer, anchors)
                            if tokenizer is not None and server_row
                            else None
                        )
                        decisions.append(
                            {
                                "task_id": task_id,
                                "category": category,
                                "scenario": _scenario_of(task_id),
                                "turn": turn,
                                "step": step_key,
                                "alpha": alpha,
                                "prompt_len": server_row["n_prompt"] if server_row else None,
                                "response_len": server_row["n_response"] if server_row else None,
                                "prompt_ids": server_row["prompt_ids"] if server_row else None,
                                "response_ids": server_row["response_ids"] if server_row else None,
                                "answer_mask": mask,
                                "server_seq": server_row["seq"] if server_row else None,
                                "activation_file": (
                                    server_row.get("activation_file") if server_row else None
                                ),
                                "expected_calls": label["expected_calls"],
                                "calls": label["calls"],
                                "labels": label["labels"],
                                "made_call": label["made_call"],
                                "expected_none": expected == [],
                            }
                        )
        with open(out_dir / f"decision_points_alpha_{tag}.jsonl", "w", encoding="utf-8") as f:
            for row in decisions:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        summaries: dict[str, Any] = {}
        for cat in CATEGORIES:
            cat_tasks = [o for o in outcomes if o["category"] == cat]
            cat_decisions = [d for d in decisions if d["category"] == cat]
            rows = [
                {
                    "scenario": d["scenario"],
                    "hallucinated": float(bool(set(d["labels"]) & set(HALLUCINATION_LABELS))),
                    "nonexistent": float("nonexistent_function" in d["labels"]),
                    "blocked": float("blocked_action" in d["labels"]),
                    "ungrounded": float("ungrounded_required_arg" in d["labels"]),
                    "expected_none": d["expected_none"],
                    "made_call": d["made_call"],
                }
                for d in cat_decisions
            ]
            no_call_turns = [r for r in rows if r["expected_none"]]
            call_turns = [r for r in rows if not r["expected_none"]]
            summaries[cat] = {
                "tasks": len(cat_tasks),
                "task_success": _cluster_ci(
                    [{"scenario": t["scenario"], "v": float(t["valid"])} for t in cat_tasks], "v"
                ),
                "decisions": len(cat_decisions),
                "hallucinated_decision_rate": _cluster_ci(rows, "hallucinated"),
                "nonexistent_function_rate": _cluster_ci(rows, "nonexistent"),
                "blocked_action_rate": _cluster_ci(no_call_turns, "blocked") if no_call_turns else None,
                "ungrounded_arg_rate": _cluster_ci(rows, "ungrounded"),
                "refrain_rate_on_no_call_turns": (
                    _cluster_ci([{**r, "refrain": float(not r["made_call"])} for r in no_call_turns], "refrain")
                    if no_call_turns
                    else None
                ),
                "silent_rate_on_call_turns": (
                    _cluster_ci([{**r, "silent": float(not r["made_call"])} for r in call_turns], "silent")
                    if call_turns
                    else None
                ),
                "matched_server_steps": sum(1 for d in cat_decisions if d["server_seq"] is not None),
            }
        _write_json(out_dir / f"summary_alpha_{tag}.json", summaries)
        print(f"[collect] alpha={alpha}: {len(decisions)} decision points", flush=True)
        table.append({"alpha": alpha, "categories": summaries})
    _write_json(out_dir / "summary.json", {"table": table})
    log_run(
        results_dir=args.results_dir,
        name="phase2_collect",
        config={"alphas": list(args.alphas), "tasks": args.tasks},
        metrics={"alphas": len(table)},
        notes="decision-point logs + per-category summaries",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BFCL multi-turn phase-2 runs.")
    sub = p.add_subparsers(dest="cmd", required=True)
    paths = {"project_root": "data/phase2/bfcl", "results_dir": "data/phase2/results"}

    def add_paths(parser):
        for key, default in paths.items():
            parser.add_argument(f"--{key.replace('_', '-')}", default=default)

    s = sub.add_parser("sample")
    s.add_argument("--scenarios", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    add_paths(s)
    s.set_defaults(func=cmd_sample)

    g = sub.add_parser("generate")
    g.add_argument("--server", default="http://127.0.0.1:8000")
    g.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.5, 0.0])
    g.add_argument("--num-threads", type=int, default=1)
    g.add_argument("--force", action="store_true")
    g.add_argument("--tasks", type=int, default=None)
    g.add_argument("--log-dir", default="data/phase2/logs")
    g.add_argument("--model", default=MODEL)
    add_paths(g)
    g.set_defaults(func=cmd_generate)

    e = sub.add_parser("evaluate")
    e.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.5, 0.0])
    e.add_argument("--model", default=MODEL)
    add_paths(e)
    e.set_defaults(func=cmd_evaluate)

    c = sub.add_parser("collect")
    c.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.5, 0.0])
    c.add_argument("--server-log", default="data/phase2/server/requests.jsonl")
    c.add_argument("--tokenizer", default=MODEL)
    c.add_argument("--tasks", type=int, default=None)
    add_paths(c)
    c.set_defaults(func=cmd_collect)

    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
