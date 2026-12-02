# Neural Nexus: From Facts to Function Calls

**Team:** Niru A, Yunseo Ju, Ishan Sharma

**Research question:** Do hallucination-associated neurons (H-Neurons) identified from factual QA also drive hallucinated tool calls in multi-turn LLM agents, and can suppressing them reduce hallucinations without hurting task completion?

## Datasets

| Dataset | Use | Source |
| --- | --- | --- |
| TriviaQA | Identify factual H-Neurons | [HF: mandarjoshi/trivia_qa](https://huggingface.co/datasets/mandarjoshi/trivia_qa) |
| BFCL v3 Multi-Turn (Base, Missing Function, Missing Parameter) | Agent evaluation and probe training | [HF: gorilla-llm/Berkeley-Function-Calling-Leaderboard](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) |
| ToolBeHonest | Extra eval on unsolvable tool tasks | [GitHub](https://github.com/ToolBeHonest/ToolBeHonest) |

**Models:** start with Gemma-3-4B-IT; add Mistral-7B-Instruct-v0.3 and Llama-3.1-8B-Instruct if compute allows (Gemma and Llama are gated on Hugging Face).

**Reference code:** [thunlp/H-Neurons](https://github.com/thunlp/H-Neurons). Do not copy it into this repo; clone it alongside and check its license before reusing code.

## Layout

Actual files in `src/` (as of 2026-11-30):

| File | Purpose |
| --- | --- |
| `__init__.py` | Package marker (empty). |
| `model.py` | Model, chat template, and neuron index map. `load_model_and_tokenizer()` loads `google/gemma-3-4b-it` in **bf16**; `chat_input_ids()` / `apply_chat()` / `generate_greedy()` handle chat templating and greedy decoding; `build_neuron_index_map()` plus `save_`/`load_neuron_index_map()` and `assert_map_match()` build and validate the flat-index <-> (layer, neuron) map. Module-level `MODEL_NAME`, `DTYPE`, `DEVICE`. |
| `suppression.py` | Reversible neuron suppression. `NeuronScalingHook` is a forward-pre hook that scales selected neurons (the input to each layer's `down_proj`) by `alpha`; `create_scaling_hooks(model, layer_neuron_map, alpha)` registers it; `verify_alpha_one_identity(model, tokenizer)` reports whether `alpha=1.0` is bit-identical to the unhooked model. |
| `pilot_gemma.py` | Goal 1 pilot entry point. Loads the model, saves `data/pilot/neuron_index_map.json`, runs a greedy smoke test, verifies the alpha=1 identity, and writes `data/pilot/pilot_summary.json` and `runs.csv`. |
| `hneurons.py` | H-Neuron identification (Goal 2). Wraps the five official `thunlp/H-Neurons` scripts (`collect_responses` -> `extract_answer_tokens` -> `sample_balanced_ids` -> `extract_activations`, run in the reference venv) and adds our train/val/test split, L1 classifier, C grid search and `h_neurons.json` writer. Needs `HNEURONS_REF` + `HREF_PYTHON`. |
| `pilot_goal2.py` | Goal 2 pilot entry point. Runs identification, then exercises toggleable suppression (`enable`/`disable`/`set_alpha`) at alpha 1.0/0.5/0.0 with a bit-identical alpha=1 check. |
| `gemma_server.py` | Phase 2 OpenAI-compatible server: bf16 Gemma + H-Neuron hook, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/control/alpha`, per-request token-id logs and optional per-token activations. |
| `agent_runs.py` | Phase 2 BFCL driver: `sample` (scenario indices), `generate` (bfcl-eval per alpha), `evaluate`, `collect` (decision-point JSONL, labels, bootstrap CIs). |
| `toolbehonest_runs.py` | Phase 2 ToolBeHonest driver: `sample`, `infer` (three diagnostic levels per alpha), `collect` (official scoring + CIs). |
| `phase2_report.py` | Renders the pod summaries into `results/phase2/` tables (`bfcl_table.csv`, `toolbehonest_table.csv`, `summary.md`). |

Planned but **not yet written** (per the project plan): `probes.py` (factual vs agent-trained probes, MLP, SAE, random-neuron baseline), `gating.py` (risk classifier that suppresses only when risk is high).

Other directories: `configs/gemma3_4b.yaml` exists; `notebooks/` and `results/` are placeholders; `data/` is local-only (never committed).

## Metrics

Hallucinated-call rate, task success rate, clarification/refusal rate, steps and latency per task, probe AUROC/F1, gated vs always-on. Use held-out tasks, random-neuron controls, multiple seeds, and `dss_common.bootstrap_ci`.



## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ../../shared
```
