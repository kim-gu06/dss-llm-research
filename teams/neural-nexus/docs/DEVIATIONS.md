# Deviations from Paper and Official Code

This file tracks every deliberate departure from the H-Neurons paper (Gao et al.
2025, arXiv 2512.01797) and the official implementation
(`thunlp/H-Neurons`).

## 1. Intervention mechanism

**Paper/official:** `intervene_model.py` mutates `down_proj.weight.data` in-place:
```python
module.weight.data[:, target_neurons] *= scale_factor
```

**Our approach:** Reversible forward-pre hook on `down_proj` input.
- **Reason:** Weight mutation is destructive and requires re-loading the model
  between alpha values. A hook is fully reversible — same model instance can be
  tested with multiple alphas sequentially.
- **Equivalence proof:** Scaling a column of `W_down` by α is equivalent to
  scaling the corresponding element of the hidden vector `h` before the
  matmul `W_down @ h`.  Both compute `α * W_down[:, i] * h[i]`.

## 2. Neuron index map

**Official:** No persistent neuron index map; scripts recompute layer/neuron
indices from the classifier each run.

**Our approach:** `build_neuron_index_map()` produces a deterministic map with a
SHA256 `map_id`. Every artifact stores this ID and loading asserts a match.
- **Reason:** Prevents silent bugs from model config changes or incorrect layer
  counts. The map is model-revision-specific.

## 3. Activation dtype

**Paper:** Uses fp16 in some configurations (mentioned in compute estimate).

**Our approach:** Strictly bf16 for anything touching activations.
- **Reason:** Gemma-3 is documented as fragile with fp16. bf16 is the official
  recommendation from Google for Gemma-3.

## 4. LLM judge model

**Paper/official:** `gpt-4o` (unspecified exact version).

**Our approach:** Will pin the exact model string in `configs/*.yaml`.
- **Reason:** Reproducibility. OpenAI updates `gpt-4o` over time; the pinned
  version ensures bit-identical judge behavior.

## 5. Scope: Mistral-7B

**Team README:** Lists Mistral-7B-Instruct-v0.3 as a candidate model.

**Our approach:** Out of scope per project plan and CLAUDE.md.
- **Reason:** Only Gemma-3-4B-IT (core) and Llama-3.1-8B-Instruct (extension)
  are in scope. Mistral was dropped to save compute.

## 6. Label convention

**Paper printed formula:** `faithful = 1` (Equation in paper).

**Paper prose:** `hallucinated = 1` (text description).

**Our approach:** `hallucinated = 1` (matches official `classifier.py` code).
- **Reason:** The code matches the prose, not the printed formula. The official
  `classifier.py` loads false answer tokens as label 1.

## 7. transformers 5.x chat-template return type

**Our original code (assuming transformers 4.x):**
`tokenizer.apply_chat_template(..., return_tensors="pt")` returns a `torch.Tensor`.

**Reality on the pod (transformers 5.24):** it returns a `BatchEncoding`
(dict-like), so passing it to `model.generate` fails with `AttributeError` on
`.shape`.

**Our approach:** `model.chat_input_ids()` normalizes both cases to an
`input_ids` tensor; `generate_greedy`, `apply_chat`, and
`suppression.verify_alpha_one_identity` all call it.
- **Reason:** Keeps the code working across transformers 4.x and 5.x without a
  hard version pin. `torch_dtype=` is also deprecated in 5.x (`dtype=` preferred)
  but still functional, so it was left as-is.

## Pending (to be resolved during pilot)


- **Gemma-3 multimodal wrapper:** The official `extract_activations.py` hooks
  modules by name substring (`'down_proj' in name`). Need to verify the layer
  path in Gemma-3's multimodal wrapper still exposes `down_proj` under the
  expected names.
