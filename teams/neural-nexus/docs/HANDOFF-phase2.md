# HANDOFF: Phase 2 (BFCL multi-turn + ToolBeHonest under H-Neuron suppression)

> **COMPLETED 2026-12-02.** The runs below happened on pod `l9xy99hlp81e7n` (RTX 4090, US-IL-1):
> BFCL 15 scenarios x 3 variants x 3 alphas (official accuracy 8.33 / 3.33 / 0.00% overall) and
> ToolBeHonest 21 items x 3 alphas. Results: `results/phase2/` (`FINDINGS.md`, tables); raw
> decision points in the local `data/phase2/`. The rest of this file is kept as the runbook and
> environment record from the session that set it up.

Written 2026-12-02 because the operator's machine shut down mid-setup. Read this first,
then `CLAUDE.md` (Phase 2 sections) and `docs/DEVIATIONS.md` (§9-13).

## Status in one line

All Phase 2 code is written and unit-tested locally; the pod is provisioned but **stopped**;
**no benchmark run has happened yet**. Setup died on a missing tarball prefix (fix below).

## What the operator decided (do not re-litigate)

- Run **all** benchmarks with **sampled** subsets if needed to fit the budget: BFCL multi-turn
  `base`, `miss_func`, `miss_param` + **ToolBeHonest**. This is the minimum study.
- Alphas **1.0 / 0.5 / 0.0**, factual H-Neurons only (50, `h_neurons/gemma-3-4b-it.json`, C=3).
- Budget: **$10 Runpod**, **≤ $3 in gpt-4o**. Stop pods promptly (standing agreement).
- Human kappa labeling of 100 decision points is **deferred**; mechanical labels are accepted
  for this phase (`docs/DEVIATIONS.md` §11).
- "If we cannot hit everything within the budget without significant quality cuts tell me;
  I can allocate more funds." — say so before shrinking the design below ~10 scenarios /
  ~3 ToolBeHonest items per subtask.

## Code that exists (uncommitted at handoff time; committed with this file if possible)

| File | Purpose |
| --- | --- |
| `src/gemma_server.py` | OpenAI-compatible server: `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, `POST /control/alpha`, `GET /control/status`, `GET /health`. Greedy, bf16, H-Neuron hook, per-request JSONL (`prompt_ids`, `response_ids`), optional per-token activations (`--capture-activations`, one `.npz` per request). |
| `src/agent_runs.py` | `sample` (shared scenario indices), `generate` (drives `python -m bfcl_eval generate` per alpha), `evaluate`, `collect` (joins server log to BFCL results by exact `formatted_prompt`, labels decision points, bootstrap CIs). |
| `src/toolbehonest_runs.py` | `sample`, `infer` (3 official levels per alpha against our server), `collect` (official scoring + CIs). No LLM judge, so $0 API cost. |
| `tests/test_phase2.py` | 18 stdlib `unittest` tests (labels, name shortening, holdout, masks, CIs). All pass locally. |
| `docs/phase2.md` | Generic runbook (git-clone variant). |

Run tests locally (no venv needed; numpy/pyyaml into /tmp):

```bash
pip3 install --target /tmp/p2libs numpy pyyaml
cd teams/neural-nexus
PYTHONPATH=/tmp/p2libs:../../shared python3 -m unittest discover -s tests -v
```

## Pod state (was running, now stopped)

- Pod `2uj3va8pm00fql`, name `neural-nexus-p2`, RTX 4090 48 GB (compute 8.9), 143 GB RAM,
  EU-CZ-1, **$0.89/hr**, container disk 60 GB, volume 60 GB mounted at `/workspace`.
- SSH (when started): `ssh root@213.192.6.99 -p 40029 -i ~/.ssh/id_ed25519_runpod`.
  IP/port change on restart; re-read with `runpodctl pod get 2uj3va8pm00fql`.
- `/workspace` is an NFS volume (persists across stop). `/root` is the container disk (also
  survives stop while the pod exists).
- On the pod right now: `/root/neural_nexus_code.tgz` (68 KB, current code), `/root/pod_setup.sh`,
  `/root/setup.log` (failed), and a **misplaced** extraction at `/workspace/teams` + `/workspace/shared`.
- **Clean up and redo** with the prefix:

```bash
rm -rf /workspace/teams /workspace/shared /workspace/dss-llm-research
mkdir -p /workspace/dss-llm-research
tar xzf /root/neural_nexus_code.tgz -C /workspace/dss-llm-research --no-same-owner
```

Then edit `pod_setup.sh` line 6 to match (`cd /workspace/dss-llm-research/teams/neural-nexus`)
and run `bash /root/pod_setup.sh`. The script installs with
`python3 -m venv --system-site-packages` so the pod's preinstalled torch 2.8+cu128 is reused
(no 2.5 GB download), then `bfcl-eval==2026.3.23`, `sentence-transformers`, and clones
ToolBeHonest to `/workspace/refs/ToolBeHonest`.

Note: `runpodctl pod list` hides stopped pods; use `pod list --all`. At handoff the account has
three **stopped** pods: this one (`2uj3va8pm00fql`, 60 GB volume -> storage billing ~$6/mo),
and two older zero-volume pods (`fnnpbj8hv0ic5g`, `7muoq7hy3pi4rj`). Remove them with
`pod remove` only with the operator's OK.

Start the pod with `runpodctl pod start 2uj3va8pm00fql`. If it fails with
"not enough free GPUs on the host" (happened before), create a fresh pod with the same
`pod create` line in `CLAUDE.md` and re-upload `neural_nexus_code.tgz` + `pod_setup.sh`
with `scp -P <port>`.

Credentials: `teams/neural-nexus/.env` holds `HF_TOKEN`, `OPENAI_API_KEY` (OpenRouter key),
`RUNPOD_KEY`. Pass them into the pod environment per command; do not commit them or leave
them on the pod. (`OPENAI_API_KEY` is not needed for these two benchmarks.)

## Next steps, in order

1. Fix extraction, rerun setup, confirm `SETUP_OK`.
2. Start the server and verify the contract:
   ```bash
   cd /workspace/dss-llm-research/teams/neural-nexus && source .venv/bin/activate
   export HF_HOME=/workspace/.cache/huggingface HF_TOKEN=...
   nohup python src/gemma_server.py --port 8000 --max-new-tokens 1024 \
       --capture-activations > data/phase2/logs/server.log 2>&1 &
   curl -s localhost:8000/control/status
   curl -s localhost:8000/v1/models
   python src/agent_runs.py sample --scenarios 2        # 6 tasks
   python src/agent_runs.py generate --alphas 1.0
   python src/agent_runs.py evaluate --alphas 1.0
   python src/agent_runs.py collect --alphas 1.0
   ```
   Check: 6 tasks scored, decision points matched (`matched_server_steps` > 0), and one
   manual look at a decision point (labels sane, `answer_mask` not all zeros on call steps).
3. Time 10 scenarios × 3 alphas; projected cost ≈ `elapsed_h × 0.89`. Report the projection
   before scaling beyond ~40 scenarios or ~6 ToolBeHonest items per subtask.
4. Full sampled sweep: `sample --scenarios 10..30`, `generate` all alphas, `evaluate`, `collect`.
5. ToolBeHonest: `sample --per-subtask 4..6`, `infer`, `collect` (`TBH_REPO=/workspace/refs/ToolBeHonest`).
6. Pull `data/phase2/results/*`, `data/phase2/toolbehonest/summary.json`, `data/phase2/logs/*`;
   write `results/phase2/` tables (alpha × category, CIs) and update `CLAUDE.md` status.
7. `runpodctl pod stop 2uj3va8pm00fql` (stop, and `pod remove` only when the volume is no longer needed).

## Contract facts verified against bfcl-eval 2026.3.23 (do not "fix" these back)

- BFCL's Gemma prompt-mode handler calls **`POST /v1/completions`** with a raw pre-formatted
  prompt and probes **`GET /v1/models`**; it does not use chat completions. ToolBeHonest uses
  `/v1/chat/completions` with one user message.
- BFCL defaults to `--temperature 0.001`; the server always decodes greedily and runs pass
  `--temperature 0.0` (deviation §10).
- `load_dataset_entry()` attaches function docs; for `miss_func` it **removes the missed doc
  from `function` and stores the doc dicts** in `missed_function[turn]`. Labels handle dicts.
- Decoded calls use short names (`mv`); docs use dotted names (`GorillaFileSystem.mv`).
- `--run-ids` reads `BFCL_PROJECT_ROOT/test_case_ids_to_generate.json` (written by `sample`).
- bfcl-eval pins `numpy==1.26.4`; the venv shadows the system numpy — works with torch 2.8.
- The BFCL "blocked turn" ground truth is `possible_answer/<id>.json` entries with `[]`;
  that is also BFCL's `multi_turn:irrelevance_error:decoder_success`.

## Known risks

- A 30-scenario × 3-alpha BFCL sweep is roughly 0.5-1 h of GPU at these speeds; ToolBeHonest
  level 3 is the slow part (long plans, up to 1024 tokens × 21-35 items × 2 variants × 3 alphas).
  Measure before committing, and if the projected total would cross ~$8, tell the operator
  (they offered more funds rather than a degraded design).
- Long prompts (multi-turn, up to ~8k tokens) with batch 1: if BFCL's per-task latency is
  dominated by prefill, raise throughput with several server workers **only if** the hook stays
  process-local (each worker loads its own model — do not do this on 24 GB).
- `collect` needs the same HuggingFace tokenizer as the server for `answer_mask`; if re-tokenization
  mismatches it falls back to all-ones (recorded in the JSONL).

## Files to read first

1. `CLAUDE.md` → "Phase 2", "Correction", "Runpod runbook", "Phase 2 implementation".
2. `docs/DEVIATIONS.md` §9-12.
3. `docs/phase2.md`.
4. `src/gemma_server.py`, `src/agent_runs.py`, `src/toolbehonest_runs.py`.
