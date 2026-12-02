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
- **No in-place mutation:** the hook returns a *scaled copy* of `down_proj`'s
  input and never mutates the caller's tensor (an in-place version corrupted a
  reused input; caught by the local self-test).
- **Toggleable:** `enable()` / `disable()` / `set_alpha()` change suppression at
  runtime on one loaded model; `disable()` and `remove()` restore the exact
  baseline output.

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

## 8. Identification backend: wrap the official scripts

**Official:** the five scripts in `thunlp/H-Neurons` (vLLM sampling, LLM answer
  tokens, CETT activations, L1 classifier).

**Our approach:** run the official scripts unchanged — in the reference venv — for
  stages 1-4, and reimplement only the classifier, the C grid search and the
  `h_neurons.json` writer (team venv).
- **Reason:** the official implementation is the paper's own, so wrapping it keeps
  our identification faithful and avoids a second, divergent CETT/sampling
  implementation. The README states no official script covers the C grid search,
  so that part is ours. The train/val/test split (official `classifier.py` trains
  and tests but does not split) is also ours.

## 9. Phase 2 serving: our own OpenAI-compatible server, not vLLM

**Official / paper:** BFCL and ToolBeHonest normally talk to vLLM or sglang.

**Our approach:** `src/gemma_server.py` loads Gemma-3-4B-IT in HuggingFace bf16, registers the
same `down_proj`-input hook, and serves the routes each harness calls: `GET /v1/models` and
`POST /v1/completions` for BFCL's prompt-mode `OSSHandler`, `POST /v1/chat/completions` for
ToolBeHonest. Alpha is switched between runs through `POST /control/alpha`; BFCL's runner and
checker are unmodified.
- **Reason:** vLLM cannot run our PyTorch forward hook, and BFCL's Gemma handler sends a
  pre-formatted raw prompt (it does its own Gemma chat templating), so the server must not
  re-apply a template on that route.
- **Verified contract:** `bfcl-eval==2026.3.23`, `bfcl_eval/model_handler/local_inference/`.

## 10. Decoding: greedy, although BFCL asks for temperature 0.001

**BFCL default:** `--temperature 0.001` (technically sampling).

**Our approach:** the server always decodes greedily, and the run is launched with
`--temperature 0.0`. Requested temperature is logged per request.
- **Reason:** the research design fixes greedy decoding; at 0.001 the outputs are
  near-greedy but the run would not be exactly reproducible.

## 11. Hallucination labels are mechanical, not human-annotated

**Research design:** two members label 100 decision points (Cohen's kappa >= 0.7).

**This phase (lead decision 2026-12-01):** minimum study, so labels come from rules over BFCL's
own decode/execute output:
- `nonexistent_function` — decoded call name is not in the turn's available function list
  (`function` minus that turn's `missed_function`).
- `blocked_action` — a call on a turn whose `possible_answer` ground truth is `[]` (this is also
  BFCL's `multi_turn:irrelevance_error:decoder_success`).
- `ungrounded_required_arg` — a call to an expected function whose keyword value appears neither
  in the step's prompt text nor in the turn's ground-truth call.
- `unnecessary_call` (real function, not the expected one) and `unparseable_call` are logged but
  excluded from the hallucination rate; BFCL task success comes from BFCL's own checker.
- **Kappa validation is deferred**, not silently dropped.

## 12. ToolBeHonest: official prompts and scoring, our generation call

**Official:** `main.py --model_type vllm` posts to a local vLLM `/v1/chat/completions` and
imports the Gemini SDK at module load.

**Our approach:** `src/toolbehonest_runs.py` imports the official prompts
(`utils.generation_prompt`), the official evaluator (`utils.process`, `utils.calculate_metrics`)
and the official embedding-based scoring from a clone outside the repo; only the HTTP generation
call is ours. No LLM judge is used, so ToolBeHonest costs no OpenAI credit.

## 13. Server unwraps Gemma's native ```tool_code fence

**Observed (2026-12-02):** Gemma-3-4B-IT answers BFCL's prompt-mode system prompt with its
native fenced format, e.g. ```` ```tool_code\n[lockDoors(unlock=True)]\n``` ````. BFCL's
`default_decode_execute_prompting` strips backticks but not the `tool_code` label, so every
step decoded to an empty turn (task accuracy 0.00%, `multi_turn:empty_turn_model_response`).

**Our approach:** `gemma_server.strip_tool_code_fence` removes the ```` ```tool_code ```` wrapper
only when the block body starts with `[` (a call list). The HTTP response the harness sees is
the bare list; the JSONL keeps `response_raw` and the exact generated token ids, and
`answer_mask` is computed against `response_raw` so it still lines up with those ids.
- **Scope:** applied identically to every alpha; the model's chosen functions and arguments
  are untouched. Disable with `--no-strip-tool-code-fence`.
- **Reason:** without it the benchmark cannot distinguish conditions at all.

## Resolved during the pilot

- **Gemma-3 multimodal wrapper:** verified on the real `google/gemma-3-4b-it`.
  The official `extract_activations.py` hooks `down_proj` by name substring and
  produced `.npy` for every target qid (603 `answer_tokens` + 606
  `all_except_answer_tokens`), so the multimodal wrapper does expose `down_proj`
  under the expected names.
