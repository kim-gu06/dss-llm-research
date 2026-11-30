"""Model loading, chat template, and neuron index map for Gemma-3-4B-IT.

Attributes:
    MODEL_NAME: The HuggingFace model identifier.
    DTYPE: The torch dtype for activations (bf16).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

MODEL_NAME = os.getenv("MODEL_NAME", "google/gemma-3-4b-it")
DTYPE = torch.bfloat16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model_and_tokenizer(
    model_name: str | None = None,
    dtype: torch.dtype = DTYPE,
    device_map: str = "auto",
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load Gemma-3-4B-IT (or override) in bf16 with the chat template.

    Args:
        model_name: Override default model identifier.
        dtype: torch dtype. Must be bf16 per project rules.
        device_map: ``auto`` for HuggingFace device_map, or ``cuda:0`` etc.

    Returns:
        Tuple of (model, tokenizer).
    """
    model_name = model_name or MODEL_NAME
    token = os.getenv("HF_TOKEN", None)

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
        token=token,
    )
    model.eval()
    return model, tokenizer


def build_neuron_index_map(config: Any) -> dict[str, Any]:
    """Build a flat <-> (layer, neuron) index map from the model config.

    For Gemma-3-4B-IT we expect 34 decoder layers each with 10,240 intermediate
    neurons.  The map is stored with a deterministic ID so downstream artifacts
    can assert they match the model that produced them.

    Args:
        config: ``AutoConfig`` or model ``config`` attribute.

    Returns:
        Dict with ``n_layers``, ``n_neurons_per_layer``, ``total_neurons``,
        ``map_id``, and lists ``layer_of`` / ``neuron_of``.
    """
    text_config = getattr(config, "text_config", config)
    n_layers: int = text_config.num_hidden_layers
    n_neurons: int = text_config.intermediate_size
    total = n_layers * n_neurons

    layer_of = [i // n_neurons for i in range(total)]
    neuron_of = [i % n_neurons for i in range(total)]

    payload = json.dumps({"n_layers": n_layers, "n_neurons": n_neurons}, sort_keys=True)
    map_id = hashlib.sha256(payload.encode()).hexdigest()[:16]

    return {
        "n_layers": n_layers,
        "n_neurons_per_layer": n_neurons,
        "total_neurons": total,
        "map_id": map_id,
        "layer_of": layer_of,
        "neuron_of": neuron_of,
    }


def save_neuron_index_map(index_map: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index_map, f, indent=2)


def load_neuron_index_map(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def assert_map_match(index_map: dict[str, Any], config: Any) -> None:
    current = build_neuron_index_map(config)
    if current["map_id"] != index_map["map_id"]:
        raise ValueError(
            f"Neuron index map mismatch: expected {index_map['map_id']}, "
            f"got {current['map_id']}"
        )


def apply_chat(
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    return_tensors: str | None = "pt",
    add_generation_prompt: bool = True,
) -> torch.Tensor | list[int]:
    """Apply the model's chat template and return token IDs.

    Args:
        tokenizer: The tokenizer (must have ``apply_chat_template``).
        messages: List of ``{"role": ..., "content": ...}`` dicts.
        return_tensors: ``"pt"`` for a ``torch.Tensor`` or ``None`` for list.
        add_generation_prompt: Whether to append the assistant-start tokens.

    Returns:
        Token IDs as a tensor (CPU, ``return_tensors="pt"``) or list.
    """
    out = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_tensors=return_tensors,
        add_generation_prompt=add_generation_prompt,
    )
    if return_tensors == "pt" and not isinstance(out, torch.Tensor):
        return out["input_ids"]  # type: ignore[return-value]
    return out  # type: ignore[return-value]


def chat_input_ids(
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> torch.Tensor:
    """Return chat-templated ``input_ids`` as a single tensor.

    transformers >=5 returns a ``BatchEncoding`` from ``apply_chat_template``;
    older versions return a plain tensor. Normalize both to an ``input_ids``
    tensor so callers can pass it straight to ``model.generate``.
    """
    enc = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_tensors="pt",
        add_generation_prompt=add_generation_prompt,
    )
    if isinstance(enc, torch.Tensor):
        return enc
    return enc["input_ids"]


def generate_greedy(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    max_new_tokens: int = 128,
) -> str:
    """Generate with greedy decoding (temperature=0) from chat messages.

    Args:
        model: The loaded model.
        tokenizer: The loaded tokenizer.
        messages: Chat-formatted messages.
        max_new_tokens: Token budget for the response.

    Returns:
        Decoded assistant response string (without special tokens).
    """
    input_ids = chat_input_ids(tokenizer, messages).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )

    response_ids = outputs[0][input_ids.shape[1] :]
    return tokenizer.decode(response_ids, skip_special_tokens=True)
