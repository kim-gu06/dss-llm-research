# Run instructions: port the Goal 1 pilot to the cluster

How to move the Gemma-3-4B-IT Goal 1 pilot from local WSL onto the Runpod pod and
run it. Code travels through **git** (or the base64 pipe when git can't reach the
pod); data and results come back the same way. Never copy secrets, weights,
datasets, or large outputs into git.

Target scripts: `src/model.py`, `src/suppression.py`, `src/pilot_gemma.py`,
`setup_pod.sh`, plus the shared package `shared/dss_common`.

## Pod reality (verified 2026-11-30 on Runpod `#fnnpbj8hv0ic5g`)

- **GPU:** RTX PRO 4000 Blackwell, 24 GB, compute 12.0 (not an RTX 3090). bf16 Gemma-3-4B-IT loads to ~8.2 GB.
- **`/workspace` is a `geesefs` FUSE volume that rejects `chmod`.** `git clone` and `python -m venv` both fail there. Put the **repo and venv on the container disk** (`/root`), which works normally but is wiped if the pod is deleted.
- **Keep `HF_HOME` on `/workspace`** (`/workspace/.cache/huggingface`): symlinks work there, so the ~8 GB model cache persists across pod restarts. hf_hub prints `Could not set the permissions ... Continuing without setting permissions` — that is that FUSE quirk and is harmless.
- **A fresh venv resolves to `torch 2.15+cu132` / `transformers 5.x`.** transformers >=5 returns a `BatchEncoding` from `apply_chat_template`, not a tensor; `model.chat_input_ids()` normalizes it. `torch_dtype=` is deprecated in favour of `dtype=` (still works).
- **SSH is the `ssh.runpod.io` proxy:** it requires a PTY and ignores a trailing command argument (it drops you into an interactive shell), and it has no sftp/rsync. Transfer files by streaming base64 through the SSH stdin pipe.

## 0. Pre-flight (local WSL)

```bash
cd /home/hi_is/DSS_research/dss-llm-research
git status -sb                 # confirm you are on neural-nexus/h-neuron-probe
git add teams/neural-nexus/src/ teams/neural-nexus/setup_pod.sh \
        teams/neural-nexus/docs/ teams/neural-nexus/CLAUDE.md
git commit -m "Goal 1 pilot: model/suppression/pilot_gemma + setup_pod"
git push origin neural-nexus/h-neuron-probe
```

## 1. Connect, then get the code onto the pod

The Runpod **Connect** tab shows the proxy command:

```bash
ssh fnnpbj8hv0ic5g-6441232d@ssh.runpod.io -i ~/.ssh/id_ed25519_runpod
```

Because `/workspace` can't host a git repo (no `chmod`), clone into the
**container disk**:

```bash
cd /root
git clone -b neural-nexus/h-neuron-probe https://github.com/<org>/dss-llm-research.git
```

If `git clone` fails on the pod (auth or FUSE), push the tree from WSL over the
proxy instead — tar it, then stream the base64 through the SSH stdin pipe and
extract with `tar`:

```bash
cd /home/hi_is/DSS_research
tar czf /tmp/repo.tgz --exclude='*/.venv' --exclude='*/__pycache__' \
    --exclude='*/data' dss-llm-research
B64=$(base64 -w0 /tmp/repo.tgz)
{ printf '%s\n' 'unset HISTFILE' "base64 -d > /root/repo.tgz <<'B64EOF'"; \
  echo "$B64"; printf '%s\n' 'B64EOF' \
  'cd /root && rm -rf dss-llm-research && tar xzf repo.tgz && rm -f repo.tgz && echo EXTRACT_OK' 'exit'; } \
  | ssh -tt -i ~/.ssh/id_ed25519_runpod fnnpbj8hv0ic5g-6441232d@ssh.runpod.io 2>/dev/null
```

## 2. Secrets (pod environment, never files)

```bash
export HF_TOKEN=hf_xxx                            # gated Gemma-3-4B-IT
export HF_HOME=/workspace/.cache/huggingface      # weights persist across restarts
# export OPENAI_API_KEY=sk_xxx                    # only needed for judge calls (Goal 2)
```

## 3. Environment setup (once per fresh pod)

`setup_pod.sh` is idempotent: it creates `.venv`, installs `requirements.txt`,
installs the shared package editable, sets `HF_HOME`, and prints `nvidia-smi`.
Run it from a directory on the **container disk** so the venv can be created:

```bash
cd /root/dss-llm-research/teams/neural-nexus
bash setup_pod.sh
source .venv/bin/activate
```

## 4. Run the Goal 1 pilot

```bash
cd /root/dss-llm-research/teams/neural-nexus
source .venv/bin/activate
mkdir -p logs
tmux new -s pilot
python src/pilot_gemma.py 2>&1 | tee logs/pilot_goal1.log
```

Expected output (matches the 2026-11-30 run):

- loads Gemma-3-4B-IT in **bf16** (~57 s);
- neuron map `34 layers x 10,240 per layer = 348,160` (`map_id=c9c462e96281ca26`);
- a greedy answer to the France prompt, with tokens/sec (~13 tok/s unbatched);
- peak VRAM ~8.2 GB;
- `Identical tokens: True` / `Identical logits: True`, max logit diff `0.0`.

The script **raises** `RuntimeError` if the alpha=1 identity check fails — a
non-zero exit means Goal 1 is not done.

Artifacts under `teams/neural-nexus/data/pilot/`: `neuron_index_map.json`,
`pilot_summary.json`, `runs.csv`.

## 5. Copy results back to WSL

On a pod with a **direct TCP** SSH endpoint, `rsync` works:

```bash
rsync -avz -e "ssh -p <port>" root@<ip>:/root/dss-llm-research/teams/neural-nexus/data/pilot/ ./data/pilot/
```

On the `ssh.runpod.io` **proxy** there is no sftp, so stream base64 instead:

```bash
HOST="fnnpbj8hv0ic5g-6441232d@ssh.runpod.io"
fetch() {  # $1 remote path, $2 local path
  local S="echo __B__; base64 -w0 '$1'; echo; echo __E__"; local B; B=$(printf '%s' "$S" | base64 -w0)
  { printf '%s\n' 'unset HISTFILE' "echo $B | base64 -d | bash" 'exit'; } \
    | ssh -tt -i ~/.ssh/id_ed25519_runpod "$HOST" 2>/dev/null > /tmp/raw.txt
  sed -n '/__B__/,/__E__/p' /tmp/raw.txt | sed '1d;$d' | tr -d '\r\n' | base64 -d > "$2"
}
R=/root/dss-llm-research/teams/neural-nexus/data/pilot
fetch "$R/pilot_summary.json" ./data/pilot/pilot_summary.json
```

## 6. Stop the pod

The pod bills while running, even idle. **Stop** it (don't just disconnect); the
`/workspace` volume persists (model cache), but the container disk — repo and
venv — is wiped on delete.

## Hyak / Slurm variant (if the target is Klone, not Runpod)

`setup_pod.sh` assumes the container's Python and no scheduler. On Hyak:

1. add `module load cuda/12.x python/3.11` before the venv step;
2. wrap the run in an `sbatch` script instead of `tmux`:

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
