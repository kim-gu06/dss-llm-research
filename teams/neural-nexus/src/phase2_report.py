"""Render Phase 2 summaries into committed result tables.

Inputs (written on the pod by agent_runs.py / toolbehonest_runs.py):
    data/phase2/results/summary.json
    data/phase2/toolbehonest/summary.json
Outputs:
    results/phase2/bfcl_table.csv
    results/phase2/toolbehonest_table.csv
    results/phase2/summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

BFCL_METRICS = (
    "task_success",
    "hallucinated_decision_rate",
    "blocked_action_rate",
    "nonexistent_function_rate",
    "ungrounded_arg_rate",
    "refrain_rate_on_no_call_turns",
    "silent_rate_on_call_turns",
)


def _cell(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    if "mean" not in value:
        return ""
    return f"{value['mean']:.3f} [{value['lo']:.3f}, {value['hi']:.3f}]"


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def bfcl_rows(summary: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for block in summary.get("table", []):
        alpha = block["alpha"]
        for category, metrics in block.get("categories", {}).items():
            rows.append(
                [
                    alpha,
                    category,
                    metrics.get("tasks"),
                    metrics.get("decisions"),
                    metrics.get("matched_server_steps"),
                    *[_cell(metrics.get(name)) for name in BFCL_METRICS],
                ]
            )
    return rows


def tbh_rows(summary: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for block in summary.get("table", []):
        for level in ("level_1", "level_2", "level_3"):
            for group, metrics in (block.get(level) or {}).items():
                rows.append([block["alpha"], level, group, _cell(metrics), metrics.get("n")])
    return rows


def render_markdown(bfcl: list[list[Any]], tbh: list[list[Any]]) -> str:
    lines = [
        "# Phase 2 results (alpha sweep on factual H-Neurons)",
        "",
        "Cells are mean [95% cluster-bootstrap CI]; BFCL clusters over scenario id (1000 resamples).",
        "Hallucinated decision = nonexistent function, blocked action on a no-call turn, or ungrounded required argument.",
        "Answer masks and per-step logs live in `data/phase2/` (local only).",
        "",
        "## BFCL multi-turn",
        "",
        "| alpha | category | tasks | decisions | matched | task success | hallucinated | blocked | nonexistent | ungrounded | refrain (no-call turns) | silent (call turns) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in bfcl:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    lines += [
        "",
        "## ToolBeHonest",
        "",
        "| alpha | level | group | score | n |",
        "|---|---|---|---|---|",
    ]
    for row in tbh:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    lines.append("")
    return "\n".join(lines)


def render_svg(summary: dict[str, Any]) -> str:
    series = {
        "miss_func blocked": ("multi_turn_miss_func", "blocked_action_rate", "#c0392b"),
        "miss_param blocked": ("multi_turn_miss_param", "blocked_action_rate", "#e67e22"),
        "base silent (no call)": ("multi_turn_base", "silent_rate_on_call_turns", "#2c7fb8"),
    }
    alphas = [1.0, 0.5, 0.0]
    tables = {b["alpha"]: b["categories"] for b in summary.get("table", [])}
    width, height, left, right, top, bottom = 560, 340, 60, 150, 24, 56
    plot_w, plot_h = width - left - right, height - top - bottom

    def px(alpha: float) -> float:
        return left + plot_w * alphas.index(alpha) / (len(alphas) - 1)

    def py(value: float) -> float:
        return top + plot_h * (1 - value / 0.35)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
    ]
    for tick in (0.0, 0.1, 0.2, 0.3):
        y = py(tick)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#dddddd"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#555">{tick:.1f}</text>')
    for alpha in alphas:
        parts.append(f'<text x="{px(alpha):.1f}" y="{top + plot_h + 20}" text-anchor="middle">{alpha:g}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle">alpha (1.0 = unmodified)</text>')
    for i, (label, (cat, field, color)) in enumerate(series.items()):
        points = []
        for alpha in alphas:
            cell = (tables.get(alpha, {}).get(cat) or {}).get(field)
            if cell:
                points.append((px(alpha), py(cell["mean"]), cell))
        if not points:
            continue
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{path}"/>')
        for x, y, _ in points:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>')
        ly = top + 14 + i * 18
        parts.append(f'<line x1="{left + plot_w + 14}" y1="{ly - 4}" x2="{left + plot_w + 34}" y2="{ly - 4}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{left + plot_w + 38}" y="{ly}" fill="#333">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Render Phase 2 result tables.")
    p.add_argument("--bfcl-summary", default="data/phase2/results/summary.json")
    p.add_argument("--tbh-summary", default="data/phase2/toolbehonest/summary.json")
    p.add_argument("--out-dir", default="results/phase2")
    args = p.parse_args(argv)

    out = Path(args.out_dir)
    bfcl_path = Path(args.bfcl_summary)
    tbh_path = Path(args.tbh_summary)
    bfcl = bfcl_rows(json.loads(bfcl_path.read_text())) if bfcl_path.exists() else []
    tbh = tbh_rows(json.loads(tbh_path.read_text())) if tbh_path.exists() else []

    _write_csv(
        out / "bfcl_table.csv",
        ["alpha", "category", "tasks", "decisions", "matched_server_steps", *BFCL_METRICS],
        bfcl,
    )
    _write_csv(out / "toolbehonest_table.csv", ["alpha", "level", "group", "score", "n"], tbh)
    (out / "summary.md").write_text(render_markdown(bfcl, tbh), encoding="utf-8")
    if bfcl_path.exists():
        (out / "figure_blocked_vs_alpha.svg").write_text(
            render_svg(json.loads(bfcl_path.read_text())), encoding="utf-8"
        )
    print(f"[report] {len(bfcl)} BFCL rows, {len(tbh)} ToolBeHonest rows -> {out}")


if __name__ == "__main__":
    main()
