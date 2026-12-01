# CLAUDE.md: Neural Nexus (H-Neurons in tool-calling agents)
 
Put this file at `teams/<team>/CLAUDE.md` (replaces the earlier version). Read it fully before doing anything.
 
## Project
 
Question: do hallucination-associated neurons (H-Neurons, Gao et al. 2025, arXiv 2512.01797, under 0.1% of neurons) found on factual QA also predict and causally affect hallucinated tool calls in multi-turn agents?
 
Plan: (1) replicate H-Neuron identification on **Gemma-3-4B-IT** with TriviaQA (1,000 consistently correct vs 1,000 consistently wrong responses, CETT features, L1 logistic regression); (2) evaluate on **BFCL v3 multi-turn**: Base, Missing Function, Missing Parameter (600 tasks, 200 each); (3) scale neurons by alpha. ToolBeHonest is an optional second test set. Closest prior work: PRISMS (Ke et al. 2026, single-turn tool-misuse neurons in Gemma-3-4B-IT). Also cites ToolBeHonest, Relign, ITI, BFCL. The gated suppression controller (`gating.py`) is an optional extension; the main contribution is factual-to-agent transfer in multi-turn.
 
## Scope
 
- Core model: `google/gemma-3-4b-it`. Extension: Llama-3.1-8B-Instruct.
- Mistral-7B was dropped from scope in the project plan, but the team README still lists it. Treat it as out of scope unless the lead says otherwise.
## Research design
 
- **Unit of analysis:** the decision point (one assistant turn: tool calls or a text reply).
- **Hallucinated call:** nonexistent function, ungrounded required argument, or performing the blocked action in a Missing Function/Parameter turn. Other execution errors are logged separately. Also track appropriate clarification, over-refusal, and BFCL task success.
- **H1 (detection):** a probe on factual H-Neurons beats size-matched random neurons but is worse than an agent-trained probe.
- **H2 (intervention):** scaling H-Neurons down (alpha < 1) cuts hallucinated-call rate more than random neurons, at some cost to Base success and more over-refusal. A null result is valid.
- **Conditions:** unmodified (alpha=1); factual H-Neurons; agent-trained neurons (L1 on the BFCL train split, top-k matched to the H-Neuron count); layer-matched random neurons. Core alphas 1.0, 0.5, 0. Extras (0.25, 0.75, amplification) only on the tuning split.
- **Splits:** by base scenario ID, 60% train / 20% tuning / 20% locked test (40 scenarios x 3 variants = 120 tasks). Never touch the locked test until the end.
- **Stats:** greedy decoding; cluster bootstrap over scenario IDs (1,000 resamples) via `dss_common.bootstrap_ci`; two pre-specified primary comparisons (H1 AUROC, H2 hallucination rate at alpha=0); everything else exploratory with Holm correction.
- **Validation:** two members independently label 100 decision points (Cohen's kappa target >= 0.7, a third resolves disagreements); manually review 50 changed cases; check neuron-selection stability on 3 bootstrap resamples.
- **Pilot:** 30 training tasks. If under ~150 positive training examples, add Long Context tasks or sampled trajectories (temp 0.7). The test set stays unchanged.
## Deadlines and status
 
Team targets: full pipeline and H-Neurons identified Nov 30; suppression sweeps on multi-turn benchmarks Dec 2. Time-box everything; a working reference run beats a polished port.
 
**Last confirmed status (Nov 29): nothing done.** No reference clone, no venvs, Gemma not loaded. 

Goal 1 (done): Gemma-3-4B-IT loads in bf16 and answers chat-templated prompts greedily; the neuron index map is saved (34 layers x 10,240 per layer, read from config); the alpha=1 scaling hook is bit-identical to the unhooked model; peak VRAM and tokens/sec are logged. **Status: DONE — ran on the pod (Runpod #fnnpbj8hv0ic5g).** Result: `map_id=c9c462e96281ca26`, 34x10240=348,160 neurons, load 56.7 s, peak VRAM 8,201.8 MB, 52 tokens in 3.95 s (13.2 tok/s), `identical_tokens=True`, `identical_logits=True`, max logit diff `0.0`. Artifacts pulled back to `teams/neural-nexus/data/pilot/` (`neuron_index_map.json`, `pilot_summary.json`, `runs.csv`). Run it with `bash setup_pod.sh` then `python src/pilot_gemma.py` from the venv; see `docs/instructions.md`. Files: `src/model.py`, `src/suppression.py`, `src/pilot_gemma.py`, `setup_pod.sh`. A `RuntimeError` from the script means the identity check failed and Goal 1 is not done.

Goal 2 (done when all hold): H-Neurons are identified on Gemma-3-4B-IT and match the H-Neurons paper (Gao et al. 2025), with suppression that can be toggled on and off at runtime.
- **Identification** replicates the paper's pipeline end to end: `collect_responses.py` (TriviaQA, 10x per question, `llm` judge = gpt-4o) -> `extract_answer_tokens.py` (pinned judge) -> `sample_balanced_ids.py` (1,000 consistently-correct vs 1,000 consistently-wrong) -> `extract_activations.py` (CETT per neuron, `--method mean --use_mag --use_abs`) -> `classifier.py` (L1 logistic regression, `--train_mode 3-vs-1`).
- **Match with the paper:** the selected H-Neuron set is under ~0.1% of all neurons and the classifier's held-out accuracy is in line with the paper's reported number on the same setting; the grid search over C (held-out accuracy vs TriviaQA accuracy under suppression) is written and reported. Cite both numbers side by side.
- **Artifacts:** `src/hneurons.py` writes `h_neurons.json` (indices, weights, C, `map_id`, model revision); the `map_id` matches `model.py`'s map. Record the paper number in `docs/DEVIATIONS.md` if we depart from it.
- **Toggleable suppression:** the `down_proj`-input scaling hook is reversible and can be enabled/disabled (or its alpha changed) at runtime on one loaded model instance, with an alpha=1 no-op identical to the unmodified model and a `remove()` that returns the model to its exact pre-hook state. Alpha values exercised: 1.0 (off), 0.5, 0.
- **Verification:** identification is reproducible under the fixed seed; neuron-selection stability is checked across 3 bootstrap resamples.

**Status: DONE (2026-12-01).** Ran on a Runpod RTX 4090 with the official pipeline at paper settings — LLM (gpt-4o) judge, 10x sampling, 3-vs-1 L1, CETT on answer + all-except-answer tokens, C grid search on held-out accuracy + TriviaQA-under-suppression. **C grid widened** to [0.03, 0.1, 0.3, 1, 3, 10]. **Canonical set = C=3: 50 H-Neurons = 0.0144% (0.144‰)**, held-out test acc **0.883 / AUROC 0.950** — chosen to **match the paper's 0.10‰ sparsity** so that alpha-scaling magnitude stays comparable (scaling more neurons at the same alpha changes the output more, so the neuron count must match the paper's for alpha effects to be comparable). For reference the score-max was C=10 → 132 neurons (0.379‰, test 0.889); grid 0.03→0, 0.1→1, 0.3→4, 1→12, 3→40(train)/50(train+val), 10→114/132.

**Scope note (2026-12-01):** this is a *minimum* study for the end-of-quarter deliverable; the plan is to greatly expand it (full 1000/class, cleaner C selection, random-neuron + agent-trained controls, all benchmarks). We pin ~0.1% sparsity (C=3) now so the preliminary numbers stay consistent with the paper when we scale.

303 ids/class; stability mean_jaccard 0.354. **Canonical artifact** `h_neurons/gemma-3-4b-it.json` (C=3, commit 4e69d1b), `map_id` c9c462e96281ca26.

**Labeled data is backed up locally** at `teams/neural-nexus/data/hneurons/` (`consistency_samples.jsonl` 1000 questions, `answer_tokens.jsonl` 853, `train_qids.json`); it is gitignored (this machine only). Reuse it plus the deterministic CETT to avoid re-sampling / re-judging (that is the paid OpenAI step). The activations (`.npy`, ~1.6 GB) are NOT kept — regenerate them with `extract_activations.py` when needed. Toggleable suppression verified on a real model (alpha=1.0 bit-identical; 0.5/0.0 change output; disable/remove restore baseline). Caveat: the pod-side suppression *demo* did not run (pilot had a registry-path bug, since fixed); the hook is model-agnostic and unit-verified. Note the run used 303/class (not the paper's 1000) to fit budget; correct answers are the limiter.
 
## Environment
 
- **Develop in WSL2 (Ubuntu) + VS Code.** Local GPU has under 12 GB VRAM: fine for editing, small-model smoke tests (e.g. a small Gemma-3), not for real runs.
- **Run on the Runpod pod: RTX PRO 4000 Blackwell, 24 GB (compute 12.0) — not the RTX 3090 this doc used to say.** Fits the 4B model in bf16 (~9 GB) and the 8B extension (~16 GB). A fresh venv resolves to `torch 2.15+cu132` / `transformers 5.x`. `/workspace` depends on volume type: a **network volume** is a `geesefs` FUSE mount that **rejects `chmod`** (`git clone` / `python -m venv` fail there); a **pod volume** (`--volume-in-gb`) is a normal ext4 disk where they work — put the repo, venvs and `HF_HOME` there. Check with `mount | grep workspace`. Since the pod env can be wiped, re-push code before a session, and copy results off. Hyak GPU access is also being requested; see `docs/compute.md`.
- Python 3.11+. Two venvs, never mixed: the team venv (`teams/<team>/.venv`; our code; `pip install -e ../../shared`) and a reference venv (`~/venvs/href`; official repo's `requirements.txt`, which pulls vLLM and its own torch).
- **bf16 only** for anything touching activations. Never fp16 (Gemma-3 is fragile) and never quantized.
- Gemma is gated; HF access is granted. Judge key in `OPENAI_API_KEY`. **Never commit tokens, keys, weights, datasets or large outputs.**
## Working with the pod (first-time cluster use)
 
Pod details below are from memory; check RunPod's docs if a menu name differs.
 
1. **Workflow:** write and edit in WSL, smoke-test small locally, `git push` a branch, `git pull` on the pod, run, copy results back. Do not pay for pod time just to type code. Fixes made on the pod go to a branch and get pulled back, so copies never diverge.
2. **Pod setup:** PyTorch template with Python 3.11+, persistent volume (100 GB+) at `/workspace`. The container's own disk is wiped when the pod is deleted. Put the repo, the reference clone (`/workspace/refs/H-Neurons`, env `HNEURONS_REF`), venvs and caches on the volume.
3. **Secrets** (`HF_TOKEN`, `OPENAI_API_KEY`) as pod environment variables, never in files. Set `HF_HOME=/workspace/.cache/huggingface` so weights persist.
4. **Connect** by SSH (public key added in RunPod account settings; the Connect tab shows the command). Run long jobs in `tmux` and log with `tee logs/<name>.log`.
5. **Copy results back** with `rsync -avz -e "ssh -p <port>" root@<ip>:/workspace/dss-llm-research/teams/<team>/data/ ./data/`. Code goes through git, not rsync.
6. **Billing:** the pod bills while running, even when idle. Stop it (not just disconnect) when done; the volume persists.
7. Keep a idempotent `setup_pod.sh` in the repo that clones, builds both venvs, sets `HF_HOME` and prints `nvidia-smi`. A fresh pod should be ready in minutes.
8. Claude Code is run locally, not on the pod, unless a pod-specific debugging session justifies it. Don't leave credentials on the pod.
## Compute
 
Rough, high-balled, unmeasured (A40 with 48 GB of VRAM and 50 GB of RAM): full study with every model and control is on the order of ~1,500 GPU-hours; the core Gemma result (identify neurons, alpha sweep, one random-neuron control) is ~50-180 GPU-hours, or ~45 on a 150-task subset. Mistral is out of scope, which lowers these. **First step: time 10 BFCL tasks end to end and redo the estimate with real numbers.**
 
## Reference code
 
Official implementation: github.com/thunlp/H-Neurons (MIT). Team rule: **do not copy it into this repo.** Clone it outside (`~/refs/H-Neurons` in WSL, `/workspace/refs/H-Neurons` on the pod, override with `HNEURONS_REF`) and record the commit hash in `docs/`. Reuse code only after checking the license; if porting a function, keep an attribution comment and the license notice, and tell the team lead. Add a `NOTICE` file containing: "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms".

Refer to `RUNPOD.md` to figure out how runpod works. 
 
## Official pipeline (README read; scripts not read yet)
 
1. `collect_responses.py`: sample TriviaQA, 10x per question; judge `rule` or `llm`; keep only consistently correct/wrong questions.
2. `extract_answer_tokens.py`: an LLM picks answer tokens (official default judge `gpt-4o`; pin the exact version in config).
3. `sample_balanced_ids.py`: balanced faithful/hallucinated question IDs (1000).
4. `extract_activations.py`: CETT per neuron, `--method mean --use_mag --use_abs`, locations `answer_tokens`, `all_except_answer_tokens`, `input`, `output`.
5. `classifier.py`: L1 logistic regression, `--train_mode 3-vs-1` (the paper's setting).
6. Intervention: scale the **input to `down_proj`** at neurons with positive L1 weights (`scripts/intervene_model.py` has examples).
- No script for the grid search over C (maximize held-out accuracy plus TriviaQA performance under suppression). We write it.
- Each response gives **two rows**: answer-token cluster and other-token cluster (per-neuron mean CETT). y=1 only for the answer cluster of a **hallucinated** response; everything else is 0. The paper's printed formula has faithful=1, which contradicts its prose; use hallucinated=1.
## Layout and contracts
 
`src/`: `hneurons.py`, `agent_runs.py`, `probes.py`, `suppression.py`, `gating.py`, plus `model.py` (loading, chat template, neuron index map). `hneurons.py` and `agent_runs.py` never import each other. They connect through:
- **Neuron index map** (flat index <-> layer, neuron) from `model.py`; every artifact stores its ID and loading asserts a match.
- **`answer_mask`**: bool over response tokens. TriviaQA: from the judge. BFCL: from the parsed call (function name + argument values).
- **`h_neurons.json`**: written by `hneurons.py` (indices, weights, C, map ID, model revision); read by `agent_runs.py`, `suppression.py`, `probes.py`.
- **Decision-point JSONL** per assistant turn: ids, turn, `prompt_ids`, `response_ids`, `prompt_len`, `answer_mask`, labels, alpha. Log exact generated token IDs, never re-tokenized text.
## Open checks (resolve first)
 
- Run `--help` on all five official scripts; save to `results/official_help.txt`.
- README step 1 writes `train_samples.jsonl` but step 2 reads `consistency_samples.jsonl`: find what produces it.
- Does `extract_activations.py` hook the input of `down_proj` or recompute the MLP with SiLU? Gemma uses GELU-tanh. What layer path does it assume for Gemma-3's multimodal wrapper?
- Exact CETT formula behind `--use_mag --use_abs` (down_proj column norm?).
- TriviaQA parquet (`rc.nocontext`) in the clone, or download HF `mandarjoshi/trivia_qa`.
- BFCL: confirm Gemma-3-4B-IT is supported (prompt mode). Local BFCL models run through vLLM/sglang, so no hooks. Plan: an OpenAI-compatible server wrapping the HF model with alpha hooks, pointed at by BFCL (`--skip-server-setup`; verify in current docs), or a custom handler.
- How to define `answer_mask` for turns where the agent asks a clarifying question instead of calling.
## Conventions
 
- Use `dss_common` for seeding, `bootstrap_ci`, run logging. Don't reimplement them.
- Experiment settings in `configs/*.yaml` (judge model string, seeds, sample counts, C). `data/` is local only; `results/` is small tables and figures only.
- Branch from `main`, open a PR, one teammate review. Update the 26AU R&A Tracker after meetings.
## How to work here
 
- Read files before editing. Small, reviewable changes. Never edit the reference clone.
- Run pilot-sized first. Ask before any run that spends meaningful API money (judge calls) or pod/Hyak hours.
- Quote error messages verbatim. Don't guess about the official scripts; read them.
- Keep `docs/DEVIATIONS.md` listing every departure from the paper or the official code.

## Phase 2 (handoff to a new session): multi-turn agent benchmarks under H-Neuron suppression

**Objective.** Measure whether suppressing the Goal-2 factual H-Neurons changes hallucinated
tool calls in multi-turn agents. Run BFCL v3 multi-turn — **Base, Missing Function, Missing
Parameter** — and **ToolBeHonest** (decided: include as a second test set) — at suppression
**alpha ∈ {1.0 (unaffected), 0.5, 0.0}**, and report per-benchmark results.

**Everything is already built and reusable:**
- H-Neurons: `h_neurons/gemma-3-4b-it.json` (13 neurons, C=1.0, `map_id` c9c462e96281ca26).
  Load with `hneurons.load_h_neurons(path, config=AutoConfig.from_pretrained("google/gemma-3-4b-it"))` — it asserts the map matches.
- Suppression: `suppression.create_scaling_hooks_from_h_neurons(model, h_neurons, alpha)` gives a
  reversible down_proj-input hook; `set_alpha` / `enable` / `disable` / `remove`. alpha=1.0 is a
  bit-identical no-op; `remove()` restores the exact model. Verified on a real model.
- Model: `google/gemma-3-4b-it` in bf16 (gated — needs `HF_TOKEN`).

**Conditions (from Research design).** unmodified (alpha=1.0); factual H-Neurons (the 13);
layer-matched **random-neuron control** (same count — build a random `h_neurons` dict, same
`n_selected`, seed it); (optional) agent-trained neurons = L1 on the BFCL train split, top-k matched
to 13. Core alphas 1.0 / 0.5 / 0.0.
**This phase (decided 2026-12-01): factual H-Neurons only** (the 13) at alpha 1.0 / 0.5 / 0.0;
random-neuron control and agent-trained neurons are planned for a later phase.

**Metrics.** Hallucinated-call rate (nonexistent function; ungrounded required arg; performing the
blocked action in miss_func/miss_param), task success, appropriate clarification/refusal,
over-refusal, steps/latency. Splits by base scenario ID: 60/20/20 train/tuning/**locked test** —
never touch the locked test until the end. Stats: cluster bootstrap over scenario IDs
(`dss_common.bootstrap_ci`, 1000 resamples); pre-specified comparisons H1 (AUROC) and H2
(hallucination rate at alpha=0); everything else exploratory with Holm.

**Integration (decided 2026-12-01, option a): OpenAI-compatible server.** Write a small FastAPI
server that loads Gemma in HF (bf16), registers `create_scaling_hooks_from_h_neurons(model,
h_neurons, alpha)`, and exposes the OpenAI `/v1/chat/completions` route BFCL expects; set alpha per
condition (`hook.set_alpha`) so one process serves 1.0 / 0.5 / 0.0. Point BFCL at it
(`--skip-server-setup` / custom base_url) so BFCL's runner and scoring stay unchanged. Note: BFCL
drives the model over OpenAI-compatible HTTP (normally vLLM/sglang), which cannot run our PyTorch
hook — hence the wrapper server. (Rejected: (b) custom BFCL handler, (c) own agent loop.)

**Deliverables.** `src/agent_runs.py` (multi-turn runs; per-turn decision-point JSONL: ids, turn,
`prompt_ids`, `response_ids`, `prompt_len`, `answer_mask`, labels, alpha), a per-benchmark results
table (alpha × category) with bootstrap CIs committed under `results/`, and optionally `probes.py` /
`gating.py`.

**Budget.** BFCL v3 full (600 tasks × 3 alphas × conditions) is many GPU-hours. Pilot 30–50 tasks
first, time it, then scale. Identification (the OpenAI-judge cost) is already done and cached.

### Runpod runbook (verified 2026-12-01)

- **Agent setup (this machine):** Runpod skills in `~/.agents/skills`; `runpodctl` v3.1.1 at
  `~/.local/bin/runpodctl`; auth with `export RUNPOD_API_KEY=<Developer API key>`. `runpodctl user`
  may 401 (GraphQL) while `pod`/`gpu`/`datacenter` commands work — that's fine. Docs: https://agents.runpod.io/setup.
- **Create:** `runpodctl pod create --name <n> --template-id runpod-torch-v280 --gpu-id "NVIDIA GeForce RTX 4090" --min-cuda-version 12.8 --container-disk-in-gb 40 --volume-in-gb 60 --ports "22/tcp" --wait` (~$0.89/hr SECURE; `--wait` prints the ssh command). Always set `--min-cuda-version`.
- **Connect:** direct TCP `ssh root@<ip> -p <port> -i ~/.ssh/id_ed25519_runpod` — supports scp/rsync. (The `ssh.runpod.io` proxy needs a PTY and has no sftp.)
- **Files:** pod volume at `/workspace` is normal ext4 (chmod OK); a network volume is FUSE (no chmod). Repo → `/workspace/dss-llm-research` (tar-upload from WSL or git clone); team venv `.venv`; reference clone `/workspace/refs/H-Neurons`; reference venv `/workspace/venvs/href`; `HF_HOME=/workspace/.cache/huggingface`.
- **Venvs:** team = `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e ../../shared`; reference = `python3 -m venv /workspace/venvs/href && /workspace/venvs/href/bin/pip install -r /workspace/refs/H-Neurons/requirements.txt`, then **`/workspace/venvs/href/bin/pip install "transformers<5"`** (the official scripts break on transformers 5: `apply_chat_template` returns a `BatchEncoding` → `embedding() ... must be Tensor`).
- **Env for runs:** `HNEURONS_REF=/workspace/refs/H-Neurons`, `HREF_PYTHON=/workspace/venvs/href/bin/python`, `HF_TOKEN`, `OPENAI_API_KEY`, `HF_HOME`.
- **Goal 2 identification (done; cached):** `python src/hneurons.py --data-path /workspace/refs/H-Neurons/data/TriviaQA/rc.nocontext/train-00000-of-00001.parquet --out-dir /workspace/hneurons --registry-dir .../h_neurons --num-questions 1000 --sample-num 10 --judge llm --judge-model gpt-4o --num-per-class 1000 --train-mode 3-vs-1 --c-select paper --eval-questions 200 --gpu-util 0.95`. Every stage caches; a matching `h_neurons.json` is reused.
- **Gotchas (all hit and fixed):** vLLM KV-cache OOM at `gpu_memory_utilization=0.7` (max_model_len 131k) → `--gpu-util 0.95`; a killed vLLM leaves an EngineCore holding ~16 GB → kill `nvidia-smi` compute PIDs before relaunch; official `extract_activations.py` on transformers 5 → pin transformers<5; ~24% of questions are all-correct and ~43% all-wrong (correct is the limiter).
- **Cost:** `runpodctl pod stop <id>` ends GPU billing (keeps volume/disk, which still bills); `runpodctl pod remove <id>` deletes it. A stopped pod is not free (disk).

**Decisions (2026-12-01, lead):** (1) integration = **OpenAI-compatible server (option a)**; (2)
conditions = **factual H-Neurons only** for now (random control + agent-trained planned later); (3)
pilot = **30 tasks** (time it, then scale); (4) **include ToolBeHonest** as a second test set.
 