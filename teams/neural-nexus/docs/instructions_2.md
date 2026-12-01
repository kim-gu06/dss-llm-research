# Instructions 2: an agent connects to Runpod and runs Goal 2

How an AI agent connects to Runpod and runs the Goal 2 H-Neuron identification on
Gemma-3-4B-IT. This is the agent-facing companion to
[`instructions.md`](instructions.md) (Goal 1, manual pod workflow).

Source of the setup steps: <https://agents.runpod.io/setup> (published at
`https://docs.runpod.io/agent-setup.md`). Runpod is spelled with one capital letter.

Goal 2 = run the paper's identification pipeline (via the official `thunlp/H-Neurons`
scripts) on the pod, write `h_neurons.json`, and demonstrate toggleable suppression.
Code: `src/hneurons.py` (wrapper), `src/pilot_goal2.py` (pilot), `src/suppression.py`
(toggleable hook).

---

## 0. Runpod agent setup (done once per machine)

### Skills (installed)

The agent skills live in the shared directory most agents read. Installed with:

```bash
npx -y skills add runpod/runpod-plugins-official --skill '*' --agent universal --yes --global
```

On this machine they are at `~/.agents/skills/` (18 skills): the `runpod` router,
`runpodctl`, `runpod-mcp`, `runpod-pod-deploy`, `runpod-pod-doctor`, `runpod-vllm`,
`runpod-usage`, `runpod-templates`, and more. `runpod-vllm` is the relevant one for
this project. If the installer wrote them elsewhere (it used the Windows Node here, so
also `C:\Users\<you>\.agents\skills`), copy them into `~/.agents/skills/`.

### CLI (installed)

`runpodctl` is the agent's control plane. Installed user-locally at `~/.local/bin/runpodctl`:

```bash
# official: curl -fsSL https://cli.runpod.net | sudo bash   (needs sudo)
# no-sudo fallback:
curl -fsSL https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-linux-amd64 \
  -o ~/.local/bin/runpodctl && chmod +x ~/.local/bin/runpodctl
runpodctl version        # expect 3.1.1 or newer (v3.1.1+ required)
runpodctl update
```

### MCP server (optional for an agent)

The hosted MCP server `https://mcp.runpod.io/` gives the same controls as structured
tool calls. Register it in the agent's own MCP config (`"runpod": {"url":
"https://mcp.runpod.io/"}` under `mcpServers`), then a **human** approves the OAuth
sign-in in a browser on first use. **An agent with no user present should skip the MCP
and use `runpodctl` with an API key instead** — OAuth is a User step.

### Auth — the only human-supplied bit

```bash
export RUNPOD_API_KEY=<your key>     # https://console.runpod.io/user/settings
runpodctl user                       # control-plane check: prints the account, or no_credentials
```

`runpodctl doctor` is the interactive variant for humans; agents use the env var. Never
print the key. If it is unset, every command returns
`{"error":"api key not found","code":"no_credentials"}`.

> **Status on this machine (2026-11-30):** skills installed, `runpodctl 3.1.1` installed,
> `RUNPOD_API_KEY` **not set**. Set it (or the MCP OAuth) before any pod work.

---

## 1. The best pathway for an agent (chosen)

For a headless agent the reliable route is **runpodctl + `RUNPOD_API_KEY`**, not the MCP
OAuth (which needs a browser and a human):

1. **Control plane:** `runpodctl` with `RUNPOD_API_KEY` exported.
2. **Provision:** create a PyTorch pod with SSH, a CUDA floor, and a disk; wait for it.
3. **Connect:** `runpodctl ssh info <pod-id>` → run `ssh` yourself (runpodctl has no shell).
4. **Deploy:** over SSH, clone the repo, build the team venv and the **reference venv**
   (vLLM), set secrets, run the pipeline.
5. **Collect:** pull `h_neurons.json` + `runs.csv` + summaries back.
6. **Teardown:** stop or terminate the pod when done.

---

## 2. Provision the pod

```bash
runpodctl gpu list                         # GPU types
runpodctl datacenter list                  # stock per data center (co-locate a volume)
runpodctl pod create --help                # live flags are authoritative

runpodctl pod create \
  --name neural-nexus-g2 \
  --template-id runpod-torch-v280 \
  --gpu-id "NVIDIA GeForce RTX 4090" \
  --min-cuda-version 12.8 \
  --container-disk-in-gb 60 \
  --volume-in-gb 100 \
  --ports "22/tcp" \
  --wait                                   # returns when ssh answers

runpodctl pod list
runpodctl pod get <pod-id>
```

Notes (from the `runpodctl` / `runpod-pod-deploy` skills):

- **Always set `--min-cuda-version 12.8`** on a GPU create; without it a modern image can
  land on a host too old and die at startup.
- **State the hourly cost before creating** — a running pod bills while idle.
- Prefer a **network volume** for the ~8 GB HF model cache across runs (attach with
  `--network-volume-id`, mounted at `/workspace`); a **pod volume** (`--volume-in-gb`) is
  simpler for a one-off but dies with the pod. Do not delete a volume to switch data
  centers.
- Stop with `runpodctl pod stop <pod-id>`; terminate (deletes the disk) with
  `runpodctl pod remove <pod-id>`. Clean up when finished.

### Connect

```bash
runpodctl ssh info <pod-id>       # prints host, port, key, and the ssh command
ssh root@<host> -p <port> -i ~/.ssh/<key>
```

runpodctl does not open a shell; run `ssh` yourself. Register your SSH key on the account
first (`runpodctl ssh list-keys` / `runpodctl ssh add-key`); a pod needs `startSsh` + a key
to be reachable.

---

## 3. Deploy Goal 2 on the pod

`/workspace` depends on volume type: a **network volume** is a `geesefs` FUSE mount that **rejects `chmod`** (`git clone` / `python -m venv` fail there), while a **pod volume** (`--volume-in-gb`) is normal ext4 where they work. On a pod volume build everything under `/workspace`; on a network volume build the repo + venvs on the container disk (`/root`) and keep `HF_HOME` on `/workspace`.

```bash
# --- secrets (pod env, never files) ---
export HF_TOKEN=hf_xxx                                   # gated Gemma-3-4B-IT
export OPENAI_API_KEY=sk_xxx                             # answer-token extraction (else --skip-answer-tokens)
export HF_HOME=/workspace/.cache/huggingface

# --- our repo (container disk) ---
cd /root
git clone -b neural-nexus/h-neuron-probe https://github.com/<org>/dss-llm-research.git
cd dss-llm-research/teams/neural-nexus

# --- team venv ---
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e ../../shared

# --- reference clone + reference venv (vLLM) ---
mkdir -p /root/refs && git clone https://github.com/thunlp/H-Neurons.git /root/refs/H-Neurons
python3 -m venv /root/venvs/href
/root/venvs/href/bin/pip install -r /root/refs/H-Neurons/requirements.txt   # pulls vLLM + its own torch
/root/venvs/href/bin/pip install "transformers<5"   # REQUIRED: official scripts fail on transformers 5 (BatchEncoding -> embedding TypeError)

export HNEURONS_REF=/root/refs/H-Neurons
export HREF_PYTHON=/root/venvs/href/bin/python
```

The two venvs are never mixed: the official scripts run in the reference venv (`HREF_PYTHON`),
our classifier / C grid search / `h_neurons.json` run in the team venv. See the `runpod-vllm`
skill for vLLM-on-Runpod guidance if the reference venv is painful to build.

---

## 4. Run the identification

```bash
cd /root/dss-llm-research/teams/neural-nexus
source .venv/bin/activate
mkdir -p logs && tmux new -s goal2

python src/hneurons.py \
  --data-path /root/refs/H-Neurons/data/TriviaQA/rc.nocontext/triviaqa_train.parquet \
  --out-dir /workspace/hneurons \
  --num-questions 1000 --sample-num 10 --judge llm --judge-model gpt-4o \
  --num-per-class 1000 --train-mode 3-vs-1 --c-select paper --eval-questions 200 --gpu-util 0.95 \
  2>&1 | tee logs/goal2_identify.log
```

- Wraps the five official scripts (`collect_responses` → `extract_answer_tokens` →
  `sample_balanced_ids` → `extract_activations`), then our train/val/test split, L1
  classifier, C grid search and `h_neurons.json` writer.
- **Caching & reuse:** `--out-dir` holds every stage's output; a stage is skipped if its
  file already exists there, and if `h_neurons.json` matches the model (`map_id` + model
  revision) the whole run **reuses it and does no work** (`--force` recomputes). Put
  `--out-dir` on the **persistent network volume** (`/workspace/...`) so the identified
  H-Neurons survive pod restarts and are never recomputed — the run is deterministic.
  The set is also written to the committed per-model file `h_neurons/<model-slug>.json`
  (default `--registry-dir h_neurons`); commit/push it so the team shares one canonical
  set per model. Each model gets its own file — see `h_neurons/README.md`.
- The paper uses the **LLM judge** (`--judge llm --judge-model gpt-4o`); `--judge rule` is a fast, free approximation. Answer-token extraction also uses OpenAI; without `OPENAI_API_KEY`, pass `--skip-answer-tokens` (whole-output).
- **`--gpu-util 0.95`** is needed: the official `collect_responses.py` leaves `max_model_len` at Gemma-3's 131k, which OOMs the vLLM KV cache at the default 0.7.
- `--c-select paper` scores each C by held-out accuracy **plus TriviaQA accuracy under
  suppression** (the paper's criterion); `--c-select acc` uses held-out accuracy only.
- A capable model may produce **few consistently-wrong answers**; if the run stops on
  `only N per class`, raise `--num-questions`.

Then the pilot (identification + toggleable-suppression demo at alpha 1.0/0.5/0.0):

```bash
python src/pilot_goal2.py \
  --data-path /root/refs/H-Neurons/data/TriviaQA/rc.nocontext/triviaqa_train.parquet \
  --num-questions 300
```

Artifacts under `teams/neural-nexus/data/hneurons/`: `h_neurons.json`,
`neuron_index_map.json`, `runs.csv`, `consistency_samples.jsonl`, `answer_tokens.jsonl`,
`train_qids.json`, and `activations/<location>/act_<qid>.npy`.

---

## 5. Match with the paper

`h_neurons.json` carries `n_selected`, `fraction_selected`, `C`, `map_id`, the model
revision and the metrics block (test accuracy, the C grid, stability). To claim "matches
the paper", report our numbers beside the paper's (arXiv 2512.01797, Table 1, model
**Gemma-3-4B**):

| Quantity | Paper (Gemma-3-4B) | Ours |
| --- | --- | --- |
| H-Neuron ratio of neurons | **0.10‰** (~0.01%) | `fraction_selected` |
| TriviaQA detection accuracy | **76.9%** (H-Neurons) vs 62.0% (random) | `metrics.test.accuracy` |
| OOD: NQ-Open / BioASQ / NonExist | 70.7 / 71.0 / 71.9 | — |

- **Sparsity:** `fraction_selected` should be in the paper's range — under ~0.1% (the run
  prints a WARNING above that). The abstract states the general bound ("less than 0.1% of
  total neurons"); Table 1 gives the per-model figure (0.10‰ for Gemma-3-4B).
- **Accuracy:** our held-out detection accuracy beside 76.9% on the same setting.
- **C grid:** the val-accuracy-vs-TriviaQA-accuracy-under-suppression table, our numbers
  next to the paper's criterion (Eq. 4 grid search, section 6.1.3).

Record any departure in `docs/DEVIATIONS.md`.

---

## 6. Collect results and stop the pod

```bash
# pull artifacts back (git for code; runpodctl or ssh for results)
runpodctl receive <pod-id>:/root/dss-llm-research/teams/neural-nexus/data/hneurons ./data/hneurons
# or, over the ssh.runpod.io proxy (no sftp), stream base64 as in instructions.md step 5

runpodctl pod stop <pod-id>        # keep the volume disk
# runpodctl pod remove <pod-id>    # terminate + delete disk when truly done
```

---

## 7. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `no_credentials` on every command | `export RUNPOD_API_KEY=...` (or the MCP OAuth sign-in) |
| `git clone` / `python -m venv` fails on `/workspace` | it's a `geesefs` network volume; use `/root` (container disk) or a pod volume |
| `embedding(): ... must be Tensor, not BatchEncoding` | official scripts on transformers 5; `pip install "transformers<5"` in the ref venv |
| vLLM `KV cache ... 4.06 GiB` error at startup | raise `--gpu-util` (0.95) |
| CUDA OOM right after relaunch | a dead vLLM EngineCore holds GPU memory; kill `nvidia-smi` compute PIDs, then start |
| pod "RUNNING" but ssh refused | creation returns at *scheduled*; use `--wait`, or retry `ssh info` |
| reference venv build fails | vLLM is heavy; see the `runpod-vllm` skill; keep it in the reference venv only |
| `only N per class` from `hneurons.py` | too few consistent answers; raise `--num-questions` |
| model download 401 | set `HF_TOKEN`; Gemma is gated |
| pod bills while idle | `runpodctl pod stop`; `--stop-after`/`--terminate-after` never worked, don't rely on them |
