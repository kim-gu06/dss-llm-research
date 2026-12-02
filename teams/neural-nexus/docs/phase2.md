# Phase 2 runbook: BFCL multi-turn + ToolBeHonest under H-Neuron suppression

## Plan

- Model: `google/gemma-3-4b-it`, bf16, H-Neurons `h_neurons/gemma-3-4b-it.json` (C=3, 50 neurons).
- Alphas: 1.0, 0.5, 0.0, one process, switched through `POST /control/alpha`.
- BFCL: `multi_turn_base`, `multi_turn_miss_func`, `multi_turn_miss_param`, same scenario indices.
- ToolBeHonest: `per-subtask` sample of `test_en.json`, levels 1-3.
- Artifacts stay under `data/phase2/` (gitignored); only tables/summaries go to `results/`.

## Pod

```bash
cd /workspace && git clone -b neural-nexus/h-neuron-probe https://github.com/kim-gu06/dss-llm-research.git
cd dss-llm-research/teams/neural-nexus
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e ../../shared
pip install "bfcl-eval==2026.3.23" sentence-transformers
```

Reference clone for ToolBeHonest (outside the repo):

```bash
git clone https://github.com/ToolBeHonest/ToolBeHonest.git /workspace/refs/ToolBeHonest
```

## Run

```bash
export HF_TOKEN=...
python src/gemma_server.py --port 8000 --capture-activations > logs/server.log 2>&1 &
python src/agent_runs.py sample --scenarios 10
python src/agent_runs.py generate --server http://127.0.0.1:8000
python src/agent_runs.py evaluate
python src/agent_runs.py collect
TBH_REPO=/workspace/refs/ToolBeHonest python src/toolbehonest_runs.py sample --per-subtask 4
TBH_REPO=/workspace/refs/ToolBeHonest python src/toolbehonest_runs.py infer --server http://127.0.0.1:8000
TBH_REPO=/workspace/refs/ToolBeHonest python src/toolbehonest_runs.py collect
```

## Pull back

```bash
tar czf /tmp/phase2.tgz data/phase2/results data/phase2/toolbehonest/summary.json \
    data/phase2/bfcl/sample_manifest.json data/phase2/logs
# then scp from the direct TCP endpoint
```

## Stop

```bash
runpodctl pod stop <pod-id>
```

## What the 2026-12-02 run actually did

- Pod: RTX 4090 (48 GB), `runpod-torch-v280`, clean venv, `numpy==1.26.4` + `torch 2.15+cu132`
  + `transformers 5.25` + `bfcl-eval==2026.3.23`; extra installs `soundfile`, `datasets<3`,
  `pyarrow<16` (bfcl's numpy pin vs pyarrow's numpy>=2 requirement).
- Server: `python src/gemma_server.py --port 8000 --max-new-tokens 1024 --capture-activations`
  (fence stripping on by default; see `DEVIATIONS.md` §13).
- BFCL: 15 shared scenario indices x 3 variants = 45 tasks per alpha, alphas 1.0 / 0.5 / 0.0,
  `--num-threads 1`, greedy.
- ToolBeHonest: 3 items per subtask (21), all three diagnostic levels, same three alphas.
- Wall clock: ~20 min per BFCL alpha on this GPU; ~0.9 USD/h.

## Notes

- BFCL project root: `data/phase2/bfcl`; result files land under `runs/alpha_*`, scores under `scores/alpha_*`.
- `REMOTE_OPENAI_BASE_URL` is set by `agent_runs.py`; `bfcl` is invoked with `--skip-server-setup --run-ids`.
- Decision points join to server requests by exact `formatted_prompt` (BFCL `--include-input-log`).
