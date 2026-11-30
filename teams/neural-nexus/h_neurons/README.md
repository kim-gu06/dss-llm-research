# H-Neurons (identified neuron sets), one file per model

This directory holds the identified H-Neuron sets, committed so the team shares one
canonical set per model. Files are named by the model slug (`google/gemma-3-4b-it` ->
`gemma-3-4b-it.json`).

Produced by `src/hneurons.py` (Goal 2), consumed by `src/suppression.py`
(`create_scaling_hooks_from_h_neurons`) and, later, `src/agent_runs.py` / `src/probes.py`.

## One file per model, not one registry

Each model gets its own file rather than a single `{ "gemma": {...}, "mistral": {...} }`
document, because:

- The consumer contract is one model at a time — a per-model file needs no sub-key
  selection.
- Adding a model is a new file, not an edit to a shared one: **no merge conflicts** when
  teammates add models concurrently, and a partial write cannot corrupt other models.
- The file already self-identifies (`model`, `model_revision`, `map_id`), so a registry
  adds indirection without information.

## Schema

```json
{
  "model": "google/gemma-3-4b-it",
  "model_revision": "<HF commit hash or null>",
  "map_id": "<sha256[:16] of the neuron index map>",
  "n_layers": 34, "n_neurons_per_layer": 10240, "total_neurons": 348160,
  "flat_indices": [123, 4567, ...],
  "weights": [0.31, 0.12, ...],
  "C": 0.1, "penalty": "l1", "train_mode": "3-vs-1",
  "n_selected": 348, "fraction_selected": 0.000999,
  "seed": 0, "created_utc": "...",
  "metrics": {"test": {...}, "grid": [...], "stability": {...}}
}
```

`map_id` must equal the value from `model.build_neuron_index_map(config)`; loading asserts
this (`load_h_neurons(path, config=...)`).

The pipeline writes this file here (committed) and a working copy at `<out-dir>/h_neurons.json`
(use `--out-dir` on the persistent network volume). A re-run whose cached file matches the
model (`map_id` + `model_revision`) is reused instead of recomputed.
