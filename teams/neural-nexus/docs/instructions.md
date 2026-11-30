# Run instructions: port the Goal 1 pilot to the cluster

How to move the Gemma-3-4B-IT Goal 1 pilot from local WSL onto the RunPod pod
(RTX 3090, 24 GB) and run it. Code travels through **git**; data and results come
back through **rsync**. Never copy secrets, weights, datasets, or large outputs
into git.

Target scripts: `src/model.py`, `src/suppression.py`, `src/pilot_gemma.py`,
`setup_pod.sh`, plus the shared package `shared/dss_common`.

## 0. Pre-flight (local WSL)

The pilot files must be committed and pushed first — an uncommitted tree will not
reach the pod.

```bash
cd /home/hi_is/DSS_research/dss-llm-research
git status -sb                 # confirm you are on neural-nexus/h-neuron-probe
git add teams/neural-nexus/src/model.py \
        teams/neural-nexus/src/suppression.py \
        teams/neural-nexus/src/pilot_gemma.py \
        teams/neural-nexus/setup_pod.sh \
        teams/neural-nexus/docs/ \
        teams/neural-nexus/results/official_help.txt \
        teams/neural-nexus/CLAUDE.md \
        teams/RUNPOD.md
git commit -m "Goal 1 pilot: model/suppression/pilot_gemma + setup_pod"
git push origin neural-nexus/h-neuron-probe
```

## 1. Connect and clone on the pod

The RunPod **Connect** tab shows the exact SSH command (host, port, key).

```bash
ssh root@<pod-ip> -p <port> -i ~/.ssh/id_ed25519

# on the pod — everything that must survive a restart goes under /workspace
cd /workspace
git clone -b neural-nexus/h-neuron-probe https://github.com/<org>/DSS_research.git dss-llm-research
cd dss-llm-research
```

If the repo is already cloned, update it instead:

```bash
cd /workspace/dss-llm-research && git pull origin neural-nexus/h-neuron-probe
```

## 2. Secrets (pod environment, never files)

Set these in the RunPod template or the pod shell. They are read with
`os.getenv`, so no code change is needed.

```bash
export HF_TOKEN=hf_xxx                            # gated Gemma-3-4B-IT
export HF_HOME=/workspace/.cache/huggingface      # weights persist across restarts
# export OPENAI_API_KEY=sk_xxx                    # only needed for judge calls (Goal 2)
```

## 3. Environment setup (run once per fresh pod)

`setup_pod.sh` is idempotent: creates `.venv`, installs `requirements.txt`,
installs the shared package editable, sets `HF_HOME`, and prints `nvidia-smi`.

```bash
cd /workspace/dss-llm-research/teams/neural-nexus
bash setup_pod.sh
source .venv/bin/activate
```

## 4. Run the Goal 1 pilot

```bash
cd /workspace/dss-llm-research/teams/neural-nexus
source .venv/bin/activate
mkdir -p logs
tmux new -s pilot
python src/pilot_gemma.py 2>&1 | tee logs/pilot_goal1.log
```

Expected output:

- loads Gemma-3-4B-IT in **bf16**;
- neuron map `34 layers x 10,240 per layer = 348,160` (counts read from config);
- a greedy answer to the France prompt, with tokens/sec;
- peak VRAM;
- `Identical tokens: True` / `Identical logits: True` for the alpha=1 hook.

The script **raises** `RuntimeError` if the alpha=1 identity check fails — a
non-zero exit means Goal 1 is not done.

Artifacts written under `teams/neural-nexus/data/pilot/`:

- `neuron_index_map.json` — flat index <-> (layer, neuron) map + `map_id`;
- `pilot_summary.json` — metrics (load time, VRAM, tokens/sec, identity flags);
- `runs.csv` — one appended run-log row (git commit + config + metrics).

## 5. Copy results back to WSL

```bash
rsync -avz -e "ssh -p <port>" \
  root@<pod-ip>:/workspace/dss-llm-research/teams/neural-nexus/data/pilot/ ./data/pilot/
```

## 6. Stop the pod

The pod bills while running, even idle. **Stop** it (don't just disconnect); the
`/workspace` volume persists, so the model cache and venv stay for next time.

## Hyak / Slurm variant (if the target is Klone, not RunPod)

`setup_pod.sh` assumes the RunPod container's Python and no scheduler. On Hyak:

1. add `module load cuda/12.x python/3.11` (match the team allocation) before the
   venv step;
2. wrap the run in an `sbatch` script instead of `tmux`, e.g.:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=pilot_goal1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --output=logs/pilot_goal1_%j.log
source .venv/bin/activate
python src/pilot_gemma.py
```

then `sbatch run_pilot.sbatch`. Keep `HF_HOME` on scratch, not home.
