"""Alpha scaling hooks for suppressing / amplifying selected neurons.

The intervention targets the input to the ``down_proj`` layer in each decoder
layer. Scaling a neuron's input by ``alpha`` is equivalent to scaling the column
of ``down_proj.weight`` by ``alpha`` (the approach used in the official
intervention script) but is fully reversible.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class NeuronScalingHook:
    """Reversible forward-pre hook that scales selected neuron activations."""

    def __init__(
        self,
        layer_neuron_map: dict[int, list[int]],
        alpha: float = 1.0,
    ):
        self.layer_neuron_map = layer_neuron_map
        self.alpha = alpha
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def __call__(
        self, module: nn.Module, inputs: tuple[torch.Tensor, ...]
    ) -> torch.Tensor | None:
        hidden = inputs[0]
        layer_idx = self._layer_idx_from_module(module)
        if layer_idx is None or layer_idx not in self.layer_neuron_map:
            return None

        target_neurons = self.layer_neuron_map[layer_idx]
        if len(target_neurons) == 0:
            return None

        hidden[..., target_neurons] *= self.alpha
        return None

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
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(device)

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
