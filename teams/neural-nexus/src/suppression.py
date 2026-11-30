"""Alpha scaling hooks for suppressing / amplifying selected neurons.

The intervention targets the input to the ``down_proj`` layer in each decoder
layer. Scaling a neuron's input by ``alpha`` is equivalent to scaling the column
of ``down_proj.weight`` by ``alpha`` (the approach used in the official
intervention script) but is fully reversible.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from model import chat_input_ids


class NeuronScalingHook:
    """Reversible forward-pre hook that scales selected neuron activations."""

    def __init__(
        self,
        layer_neuron_map: dict[int, list[int]],
        alpha: float = 1.0,
    ):
        self.layer_neuron_map = layer_neuron_map
        self.alpha = alpha
        self.enabled = True
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def __call__(
        self, module: nn.Module, inputs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...] | None:
        if not self.enabled:
            return None
        layer_idx = self._layer_idx_from_module(module)
        if layer_idx is None or layer_idx not in self.layer_neuron_map:
            return None

        target_neurons = self.layer_neuron_map[layer_idx]
        if len(target_neurons) == 0:
            return None

        hidden = inputs[0]
        scaled = hidden.clone()
        scaled[..., target_neurons] = scaled[..., target_neurons] * self.alpha
        return (scaled, *inputs[1:])

    @staticmethod
    def _layer_idx_from_module(module: nn.Module) -> int | None:
        name = getattr(module, "_name", None)
        if name is None:
            return None
        parts = name.split(".")
        for p in parts:
            if p.isdigit():
                return int(p)
        return None

    def register(self, model: nn.Module) -> "NeuronScalingHook":
        for name, module in model.named_modules():
            if "down_proj" in name and isinstance(module, nn.Linear):
                module._name = name  # type: ignore[attr-defined]
                handle = module.register_forward_pre_hook(self)
                self._handles.append(handle)
        return self

    def remove(self) -> "NeuronScalingHook":
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        return self

    # --- Toggleable controls -------------------------------------------------

    def set_alpha(self, alpha: float) -> "NeuronScalingHook":
        """Change the suppression strength at runtime."""
        self.alpha = float(alpha)
        return self

    def enable(self) -> "NeuronScalingHook":
        """Turn suppression on (the hook is registered, so it takes effect)."""
        self.enabled = True
        return self

    def disable(self) -> "NeuronScalingHook":
        """Turn suppression off; the hook stays registered but does nothing."""
        self.enabled = False
        return self

    @property
    def active(self) -> bool:
        return self.enabled

    def __enter__(self) -> "NeuronScalingHook":
        return self.enable()

    def __exit__(self, *exc: object) -> bool:
        self.remove()
        return False


def create_scaling_hooks(
    model: nn.Module,
    layer_neuron_map: dict[int, list[int]],
    alpha: float = 1.0,
) -> NeuronScalingHook:
    """Create and register a scaling hook on *model*."""
    hook = NeuronScalingHook(layer_neuron_map, alpha=alpha)
    hook.register(model)
    return hook


def verify_alpha_one_identity(
    model: nn.Module,
    tokenizer: Any,
    prompt_text: str = "What is the capital of France?",
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Verify that ``alpha=1.0`` produces bit-identical logits/tokens."""
    device = next(model.parameters()).device
    messages = [{"role": "user", "content": prompt_text}]
    input_ids = chat_input_ids(tokenizer, messages).to(device)

    model.eval()
    with torch.no_grad():
        baseline_out = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    baseline_tokens = baseline_out.sequences[0]
    baseline_logits = torch.stack(baseline_out.logits)

    dummy_map = {0: [0]}
    hook = create_scaling_hooks(model, dummy_map, alpha=1.0)

    with torch.no_grad():
        hooked_out = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    hooked_tokens = hooked_out.sequences[0]
    hooked_logits = torch.stack(hooked_out.logits)

    hook.remove()

    identical_tokens = torch.equal(baseline_tokens, hooked_tokens)
    identical_logits = torch.allclose(baseline_logits, hooked_logits, rtol=1e-5, atol=1e-5)

    return {
        "identical_tokens": bool(identical_tokens),
        "identical_logits": bool(identical_logits),
        "baseline_tokens": baseline_tokens.cpu().tolist(),
        "hooked_tokens": hooked_tokens.cpu().tolist(),
        "logits_max_diff": float((baseline_logits - hooked_logits).abs().max()),
    }


def layer_neuron_map_from_flat(
    flat_indices: Sequence[int], n_neurons_per_layer: int
) -> dict[int, list[int]]:
    """Convert flat neuron indices into ``{layer: [neuron, ...]}``.

    Args:
        flat_indices: Indices into the flattened ``n_layers * n_neurons`` space.
        n_neurons_per_layer: Width of one layer's MLP intermediate size.

    Returns:
        Mapping from layer index to the sorted neuron indices in that layer.
    """
    out: dict[int, list[int]] = {}
    for idx in flat_indices:
        layer, neuron = divmod(int(idx), n_neurons_per_layer)
        out.setdefault(layer, []).append(neuron)
    return {layer: sorted(set(ns)) for layer, ns in out.items()}


def create_scaling_hooks_from_h_neurons(
    model: nn.Module,
    h_neurons: str | Path | dict[str, Any],
    alpha: float = 1.0,
) -> NeuronScalingHook:
    """Register a scaling hook from an ``h_neurons.json`` (path or loaded dict).

    The dict must carry ``flat_indices`` and ``n_neurons_per_layer`` (as written
    by ``hneurons.py``).
    """
    if isinstance(h_neurons, (str, Path)):
        with open(h_neurons, encoding="utf-8") as f:
            h_neurons = json.load(f)
    n_per_layer = int(h_neurons["n_neurons_per_layer"])
    layer_map = layer_neuron_map_from_flat(h_neurons["flat_indices"], n_per_layer)
    hook = NeuronScalingHook(layer_map, alpha=alpha)
    hook.register(model)
    return hook
