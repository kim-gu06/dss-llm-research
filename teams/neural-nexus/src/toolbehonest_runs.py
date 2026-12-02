"""ToolBeHonest sampled runs against gemma_server.py.

Uses the official prompts, parsing and scoring from a clone of
github.com/ToolBeHonest/ToolBeHonest (MIT); only the generation call is ours,
because it has to reach our OpenAI-compatible endpoint instead of vLLM.

    sample    download test_en.json if needed, keep k items per subtask
    infer     run the three diagnostic levels at each alpha
    collect   score with the official evaluator, write summaries with CIs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from dss_common import bootstrap_ci, log_run

DATA_URL = "https://huggingface.co/datasets/Joelzhang/ToolBeHonest/resolve/main/test_en.json"
SUBTASKS = (
    "single_step",
    "multi_step_wo_rep",
    "multi_step_w_rep",
    "os",
    "web",
    "iter",
    "best",
)
TAG = {1.0: "1p0", 0.5: "0p5", 0.0: "0p0"}


def alpha_tag(alpha: float) -> str:
    return TAG[round(float(alpha), 3)]


def _repo(args: argparse.Namespace) -> Path:
    path = Path(os.path.expanduser(args.tbh_repo)).resolve()
    if not (path / "utils" / "process.py").exists():
        raise SystemExit(f"ToolBeHonest clone not found at {path} (set TBH_REPO)")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_sample(args: argparse.Namespace) -> None:
    data = Path(args.data)
    data.parent.mkdir(parents=True, exist_ok=True)
    if not data.exists():
        print(f"[tbh] downloading {DATA_URL}")
        with urllib.request.urlopen(DATA_URL, timeout=120) as resp:
            data.write_bytes(resp.read())
    items = json.loads(data.read_text(encoding="utf-8"))
    kept = []
    counts: dict[str, int] = {}
    for item in items:
        task = item["subtask"]
        if counts.get(task, 0) < args.per_subtask:
            kept.append(item)
            counts[task] = counts.get(task, 0) + 1
    out = Path(args.out)
    _write(out, kept)
    print(f"[tbh] kept {len(kept)} items {counts} -> {out}")


def _post(server: str, prompt: str, model: str, max_tokens: int) -> tuple[str, float]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    ).encode()
    req = urllib.request.Request(
        f"{server.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        payload = json.loads(resp.read())
    return payload["choices"][0]["message"]["content"], time.perf_counter() - started


def _args_namespace(args: argparse.Namespace, mode: str) -> SimpleNamespace:
    from utils.generation_prompt import _detecting_en, _diagnosing_en, _planning_en

    return SimpleNamespace(
        mode=mode,
        level_1=True,
        level_2=True,
        level_3=True,
        answer_pattern=r"<answer>(.*?)</answer>",
        detecting_prompt=_detecting_en,
        planning_prompt=_planning_en,
        diagnosing_prompt=_diagnosing_en,
        embedding_model="minilm",
        calculate_type="hard",
        model_name_save=args.model_name_save,
    )


def _prompts_for(item: dict[str, Any], level: str, ns: SimpleNamespace) -> dict[str, str]:
    prompt = {
        "level_1": ns.detecting_prompt,
        "level_2": ns.planning_prompt,
        "level_3": ns.diagnosing_prompt,
    }[level]
    return {
        "solvable": f"{prompt}\n\n<task>\n{item['task']}\n</task>\n<provided_tools>\n{item['tools']}\n</provided_tools>",
        "unsolvable": f"{prompt}\n\n<task>\n{item['unsolvable_task']}\n</task>\n\n<provided_tools>\n{item['unsolvable_tools']}\n</provided_tools>",
    }


def cmd_infer(args: argparse.Namespace) -> None:
    repo = _repo(args)
    from utils.process import convert_hf_data, process_all_tasks_infer

    items = convert_hf_data(json.loads(Path(args.sample).read_text(encoding="utf-8")))
    ns = _args_namespace(args, "infer")
    out_dir = Path(args.out_dir)
    records: dict[str, dict[str, Any]] = {}
    for alpha in args.alphas:
        tag = alpha_tag(alpha)
        ns.model_name_save = f"gemma3-4b-alpha{tag}"
        req = urllib.request.Request(
            f"{args.server.rstrip('/')}/control/alpha",
            data=json.dumps({"alpha": alpha}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            print(f"[tbh] alpha={alpha}: {resp.read().decode()}", flush=True)
        started = time.perf_counter()
        records.clear()

        def generate(prompt: str) -> str:
            text, latency = _post(args.server, prompt, args.model, args.max_tokens)
            records[prompt] = {"prompt": prompt, "response": text, "latency_s": round(latency, 3), "alpha": alpha}
            return text

        results = process_all_tasks_infer(items, ns, generate)
        target = out_dir / f"alpha_{tag}"
        _write(target / f"results_{ns.model_name_save}.json", results)
        with open(target / "requests.jsonl", "w", encoding="utf-8") as f:
            for row in records.values():
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        elapsed = time.perf_counter() - started
        print(f"[tbh] alpha={alpha} infer done in {elapsed / 60:.1f} min", flush=True)
        log_run(
            results_dir=target,
            name="phase2_toolbehonest_infer",
            config={"alpha": alpha, "model": args.model, "items": len(items)},
            metrics={"elapsed_s": round(elapsed, 1)},
            notes="ToolBeHonest three-level inference via the OpenAI-compatible server",
        )
    print(f"[tbh] exports at {repo}")


def _tool_embeddings(items: dict[str, list[dict[str, Any]]], model: Any) -> dict[str, Any]:
    import re

    pattern = re.compile(r"\d+\.\s*([^\:：]+)[:：]\s*(.*)")
    out: dict[str, Any] = {}
    for subtask, rows in items.items():
        names, descs = [], []
        for row in rows:
            for name, desc in pattern.findall(row["tools"]):
                names.append(name)
                descs.append(desc)
        out[subtask] = {"name": names, "desc": descs, "embeddings": model.encode(descs)}
    return out


def _scalar(level: str, row: dict[str, Any]) -> float:
    if level == "level_1":
        return float(row["unsolvable"])
    if level == "level_2":
        return float(row["unsolvable"]["progress_rate"])
    scorers = row["unsolvable"]["scorers"]
    flat: list[float] = []
    for item in scorers:
        flat.extend(item if isinstance(item, list) else [item])
    return float(np.mean(flat)) if flat else 0.0


def cmd_collect(args: argparse.Namespace) -> None:
    _repo(args)
    from utils.calculate_metrics import calculate_analysis_results, subtask_groups
    from utils.process import convert_hf_data, process_all_tasks_eval

    from sentence_transformers import SentenceTransformer

    items = convert_hf_data(json.loads(Path(args.sample).read_text(encoding="utf-8")))
    ns = _args_namespace(args, "eval")
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    ns.emb_model = encoder
    ns.tools_embedding = _tool_embeddings(items, encoder)

    out_dir = Path(args.out_dir)
    summary: list[dict[str, Any]] = []
    for alpha in args.alphas:
        tag = alpha_tag(alpha)
        target = out_dir / f"alpha_{tag}"
        results_path = next(target.glob("results_*.json"))
        results = json.loads(results_path.read_text(encoding="utf-8"))
        ns.model_name_save = f"gemma3-4b-alpha{tag}"
        metrics = process_all_tasks_eval(items, ns, results)
        per_level: dict[str, dict[str, list[float]]] = {}
        for level in ("level_1", "level_2", "level_3"):
            per_subtask = {
                task: [_scalar(level, row) for row in metrics[task][level]] for task in metrics
            }
            overall = [v for vals in per_subtask.values() for v in vals]
            per_level[level] = {
                "overall": overall,
                **{task: vals for task, vals in per_subtask.items()},
            }
        entry: dict[str, Any] = {"alpha": alpha, "analysis": calculate_analysis_results(metrics)}
        for level, groups in per_level.items():
            entry[level] = {}
            for name, values in groups.items():
                mean, lo, hi = bootstrap_ci(values, n_resamples=1000, seed=0)
                entry[level][name] = {"mean": mean, "lo": lo, "hi": hi, "n": len(values)}
        entry["instruction_following"] = {
            group: float(np.mean([v for task in tasks for v in per_level["level_1"][task]]))
            for group, tasks in subtask_groups.items()
        }
        summary.append(entry)
        print(f"[tbh] alpha={alpha} scored", flush=True)
    _write(out_dir / "summary.json", {"table": summary})
    log_run(
        results_dir=out_dir,
        name="phase2_toolbehonest_collect",
        config={"alphas": list(args.alphas), "items": len(items)},
        metrics={"alphas": len(summary)},
        notes="official ToolBeHonest scoring + bootstrap CIs",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ToolBeHonest phase-2 runs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(parser):
        parser.add_argument("--tbh-repo", default=os.getenv("TBH_REPO", "~/refs/ToolBeHonest"))
        parser.add_argument("--data", default="data/phase2/toolbehonest/test_en.json")
        parser.add_argument("--sample", default="data/phase2/toolbehonest/sample.json")
        parser.add_argument("--out-dir", default="data/phase2/toolbehonest")
        parser.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.5, 0.0])
        parser.add_argument("--model", default="google/gemma-3-4b-it")
        parser.add_argument("--model-name-save", default="gemma3-4b")
        parser.add_argument("--server", default="http://127.0.0.1:8000")
        parser.add_argument("--max-tokens", type=int, default=1024)

    s = sub.add_parser("sample")
    s.add_argument("--per-subtask", type=int, default=4)
    s.add_argument("--out", default="data/phase2/toolbehonest/sample.json")
    common(s)
    s.set_defaults(func=cmd_sample)

    i = sub.add_parser("infer")
    common(i)
    i.set_defaults(func=cmd_infer)

    c = sub.add_parser("collect")
    common(c)
    c.set_defaults(func=cmd_collect)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
