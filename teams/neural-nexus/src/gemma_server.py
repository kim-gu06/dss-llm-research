"""OpenAI-compatible server for Gemma-3-4B-IT with H-Neuron alpha scaling.

Serves the routes BFCL's OSS prompt-mode handler uses (``GET /v1/models``,
``POST /v1/completions``) plus ``POST /v1/chat/completions`` for ToolBeHonest,
and a small control API so one process can serve every suppression condition.
Every generation is logged with its exact token ids; optionally the
``down_proj`` input at the suppressed neurons is stored per generated token.

Run from ``teams/neural-nexus``::

    python src/gemma_server.py --port 8000 --log-dir data/phase2/server

Environment: ``HF_TOKEN`` for the gated model, ``HF_HOME`` for the cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from transformers import AutoConfig

from hneurons import load_h_neurons
from model import DTYPE, MODEL_NAME, build_neuron_index_map, load_model_and_tokenizer
from suppression import NeuronScalingHook, create_scaling_hooks_from_h_neurons


class ActivationCapture:
    """Collects the ``down_proj`` input at selected neurons for each generated token.

    Registered after the scaling hook, so it records the scaled activations the
    layer actually consumes. One vector per forward pass: the prefill pass
    contributes its last position and each cached decode step contributes one.
    """

    def __init__(self, layer_neuron_map: dict[int, list[int]]):
        self.layer_neuron_map = layer_neuron_map
        self.capturing = False
        self._records: dict[int, list[torch.Tensor]] = {}
        self._handles: list[Any] = []

    def __call__(self, module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]):
        if not self.capturing:
            return None
        hidden = inputs[0]
        if hidden.dim() != 3:
            return None
        layer = NeuronScalingHook._layer_idx_from_module(module)
        if layer is None or layer not in self.layer_neuron_map:
            return None
        neurons = self.layer_neuron_map[layer]
        self._records.setdefault(layer, []).append(
            hidden[0, -1, neurons].detach().to("cpu", dtype=torch.float32)
        )
        return None

    def register(self, model: torch.nn.Module) -> "ActivationCapture":
        for name, module in model.named_modules():
            if "down_proj" in name and isinstance(module, torch.nn.Linear):
                if getattr(module, "_name", None) is None:
                    module._name = name  # type: ignore[attr-defined]
                self._handles.append(module.register_forward_pre_hook(self))
        return self

    def reset(self) -> None:
        self._records.clear()
        self.capturing = True

    def stop(self) -> None:
        self.capturing = False

    def save(self, path: Path) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        column_layer_neuron: list[list[int]] = []
        for layer in sorted(self._records):
            vectors = self._records[layer]
            if not vectors:
                continue
            arrays[f"layer_{layer}"] = torch.stack(vectors).numpy()
            column_layer_neuron.extend([[layer, n] for n in self.layer_neuron_map[layer]])
        np.savez_compressed(
            path, **arrays, columns_layer_neuron=np.asarray(column_layer_neuron, dtype=np.int32)
        )
        return {"file": path.name, "n_tokens": int(next(iter(arrays.values())).shape[0]) if arrays else 0}


_FENCE_PREFIX = re.compile(r"^\s*```(?:tool_code|python|json)?[ \t]*\n")


def strip_tool_code_fence(text: str) -> str:
    """Unwrap Gemma's native ```tool_code block when it holds a call list.

    BFCL's prompt-mode decoder strips backticks but not the ``tool_code`` label,
    so the raw response parses as an empty turn. Only a fenced list is unwrapped;
    any other prose is returned unchanged.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    body = _FENCE_PREFIX.sub("", stripped, count=1)
    if body.endswith("```"):
        body = body[:-3].rstrip()
    return body if body.lstrip().startswith("[") else text


class RequestLog:
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / "requests.jsonl"
        self._lock = threading.Lock()
        self._seq = 0

    def next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def write(self, record: dict[str, Any]) -> None:
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


class Server:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.log = RequestLog(Path(args.log_dir))
        self.model_name = args.model
        print(f"[server] loading {args.model} in {DTYPE} ...", flush=True)
        t0 = time.perf_counter()
        self.model, self.tokenizer = load_model_and_tokenizer(args.model, dtype=DTYPE)
        print(f"[server] loaded in {time.perf_counter() - t0:.1f}s", flush=True)

        config = AutoConfig.from_pretrained(args.model)
        index_map = build_neuron_index_map(config)
        self.map_id = index_map["map_id"]
        h_neurons = load_h_neurons(args.h_neurons, config=config)
        self.n_neurons = h_neurons["n_selected"]
        self.alpha = float(args.alpha)
        self.hook: NeuronScalingHook = create_scaling_hooks_from_h_neurons(
            self.model, h_neurons, alpha=self.alpha
        )
        self.layer_neuron_map = self.hook.layer_neuron_map
        self.capture = ActivationCapture(self.layer_neuron_map).register(self.model)
        if args.capture_activations:
            print("[server] activation capture enabled", flush=True)

        self.gen_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.in_flight = 0
        self.served = 0
        self.started = time.time()

        eos = self.tokenizer.eos_token_id
        end_of_turn = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        stop_ids = {int(i) for i in (eos, end_of_turn) if isinstance(i, int) and i >= 0}
        self.stop_ids = sorted(stop_ids | {1})
        pad = self.tokenizer.pad_token_id
        self.pad_id = int(pad if pad is not None else eos)
        print(
            f"[server] H-Neurons={self.n_neurons} map_id={self.map_id} "
            f"alpha={self.alpha} stop_ids={self.stop_ids}",
            flush=True,
        )

    def _generate_ids(self, input_ids: torch.Tensor, max_new_tokens: int):
        self.capture.reset() if self.args.capture_activations else None
        with torch.no_grad():
            out = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.stop_ids,
                pad_token_id=self.pad_id,
            )
        if self.args.capture_activations:
            self.capture.stop()
        new_ids = out[0, input_ids.shape[1] :].tolist()
        finished = bool(new_ids) and new_ids[-1] in self.stop_ids
        return new_ids, ("stop" if finished or len(new_ids) < max_new_tokens else "length")

    def account(self, delta: int) -> None:
        with self.state_lock:
            self.in_flight += delta
            if delta < 0:
                self.served += 1

    def complete(
        self,
        prompt: str,
        max_new_tokens: int,
        route: str,
        requested_temperature: float | None,
        use_chat_template: bool = False,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        cap = min(int(max_new_tokens or self.args.max_new_tokens), self.args.max_new_tokens)
        with self.gen_lock:
            self.account(+1)
            try:
                if use_chat_template:
                    enc = self.tokenizer.apply_chat_template(
                        messages or [{"role": "user", "content": prompt}],
                        tokenize=True,
                        return_tensors="pt",
                        add_generation_prompt=True,
                    )
                    input_ids = enc if isinstance(enc, torch.Tensor) else enc["input_ids"]
                    input_ids = input_ids.to(self.model.device)
                else:
                    input_ids = self.tokenizer(
                        prompt, return_tensors="pt", add_special_tokens=False
                    ).input_ids.to(self.model.device)
                t0 = time.perf_counter()
                new_ids, finish = self._generate_ids(input_ids, cap)
                latency = time.perf_counter() - t0
                seq = self.log.next_seq()
                raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
                text = strip_tool_code_fence(raw_text) if self.args.strip_tool_code_fence else raw_text
                record: dict[str, Any] = {
                    "seq": seq,
                    "ts": time.time(),
                    "route": route,
                    "model": self.model_name,
                    "alpha": self.alpha,
                    "enabled": self.hook.enabled,
                    "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest(),
                    "prompt": prompt,
                    "prompt_ids": input_ids[0].tolist(),
                    "response": text,
                    "response_raw": raw_text,
                    "response_ids": new_ids,
                    "n_prompt": int(input_ids.shape[1]),
                    "n_response": len(new_ids),
                    "finish": finish,
                    "latency_s": round(latency, 3),
                    "requested_temperature": requested_temperature,
                    "max_new_tokens": cap,
                }
                if self.args.capture_activations:
                    info = self.capture.save(
                        Path(self.args.log_dir) / "activations" / f"act_{seq:06d}.npz"
                    )
                    record["activation_file"] = f"activations/{info['file']}"
                    record["activation_tokens"] = info["n_tokens"]
                self.log.write(record)
                self.account(-1)
            except Exception:
                self.account(-1)
                raise
        return {
            "seq": seq,
            "text": text,
            "prompt_tokens": int(input_ids.shape[1]),
            "completion_tokens": len(new_ids),
            "finish": finish,
        }


def build_app(server: Server) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": server.model_name,
                    "object": "model",
                    "created": int(server.started),
                    "owned_by": "neural-nexus",
                }
            ],
        }

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise HTTPException(status_code=400, detail="only one prompt per request")
            prompt = prompt[0]
        result = server.complete(
            prompt,
            int(body.get("max_tokens") or server.args.max_new_tokens),
            route="completions",
            requested_temperature=body.get("temperature"),
        )
        text = result["text"]
        for stop in body.get("stop") or []:
            if stop in text:
                text = text[: text.index(stop)]
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:24]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": server.model_name,
            "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": result["finish"]}],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            },
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        result = server.complete(
            prompt,
            int(body.get("max_tokens") or server.args.max_new_tokens),
            route="chat_completions",
            requested_temperature=body.get("temperature"),
            use_chat_template=True,
            messages=messages,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": server.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result["text"]},
                    "finish_reason": result["finish"],
                }
            ],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            },
        }

    @app.get("/control/status")
    def status():
        return {
            "model": server.model_name,
            "map_id": server.map_id,
            "n_neurons": server.n_neurons,
            "alpha": server.alpha,
            "enabled": server.hook.enabled,
            "in_flight": server.in_flight,
            "served": server.served,
            "capture_activations": bool(server.args.capture_activations),
            "log_path": str(server.log.path),
        }

    @app.post("/control/alpha")
    async def set_alpha(request: Request):
        body = await request.json()
        alpha = float(body["alpha"])
        enabled = bool(body.get("enabled", True))
        if not server.gen_lock.acquire(timeout=600):
            raise HTTPException(status_code=409, detail="server busy")
        try:
            server.alpha = alpha
            server.hook.set_alpha(alpha)
            server.hook.enabled = enabled
        finally:
            server.gen_lock.release()
        return {"alpha": server.alpha, "enabled": server.hook.enabled}

    @app.get("/health")
    def health():
        return {"ok": True}

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gemma-3-4B-IT OpenAI-compatible server with H-Neuron scaling.")
    p.add_argument("--model", default=MODEL_NAME)
    p.add_argument("--h-neurons", default="h_neurons/gemma-3-4b-it.json")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log-dir", default="data/phase2/server")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--capture-activations", action="store_true")
    p.add_argument("--strip-tool-code-fence", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    server = Server(args)
    uvicorn.run(build_app(server), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
