#!/usr/bin/env python3
from __future__ import annotations

"""Bring up one real Gemma 4 text decoder block on the public Cera API.

This harness mirrors the Hugging Face text-model implementation for layer 0:

- local config: /cb/home/kevint/models/gemma-4-31B-it/config.json
- source inspected during bringup:
  /cb/home/kevint/.venvs/gemma4-chat311/lib/python3.11/site-packages/transformers/models/gemma4/modeling_gemma4.py
  classes: Gemma4TextDecoderLayer, Gemma4TextAttention, Gemma4TextMLP, Gemma4RMSNorm
"""

import argparse
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

import cera


ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path("/cb/home/kevint/models/gemma-4-31B-it")
HF_SOURCE_PATH = Path(
    "/cb/home/kevint/.venvs/gemma4-chat311/lib/python3.11/site-packages/transformers/models/gemma4/modeling_gemma4.py"
)
LAYER_INDEX = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dump-json", action="store_true")
    return parser.parse_args()


def read_text_config() -> dict[str, Any]:
    config = json.loads((MODEL_DIR / "config.json").read_text())
    return config["text_config"]


class SafeTensorLoader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.header_cache: dict[Path, tuple[int, dict[str, Any]]] = {}

    def load(self, name: str) -> np.ndarray:
        shard = self.index[name]
        path = self.model_dir / shard
        data_base, header = self._header(path)
        info = header[name]
        start, end = info["data_offsets"]

        with open(path, "rb") as handle:
            handle.seek(data_base + start)
            raw = handle.read(end - start)

        return self._decode(raw, info["dtype"], info["shape"])

    def _header(self, path: Path) -> tuple[int, dict[str, Any]]:
        cached = self.header_cache.get(path)
        if cached is not None:
            return cached

        with open(path, "rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))

        cached = (8 + header_len, header)
        self.header_cache[path] = cached
        return cached

    @staticmethod
    def _decode(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
        if dtype == "BF16":
            values = np.frombuffer(raw, dtype=np.uint16)
            values = (values.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F32":
            values = np.frombuffer(raw, dtype=np.float32)
        elif dtype == "F16":
            values = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        else:
            raise ValueError(f"Unsupported safetensors dtype: {dtype}")
        return values.reshape(shape).astype(np.float32, copy=False)


def rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    y = x / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + eps)
    if weight is not None:
        y = y * weight
    return y


def gelu_pytorch_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * np.power(x, 3))))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def make_rope_tables(seq_len: int, head_dim: int, rope_theta: float) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    positions = np.arange(seq_len, dtype=np.float32)[:, None]
    freqs = positions * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def build_reference(
    weights: dict[str, np.ndarray],
    hidden_states: np.ndarray,
    position_ids: np.ndarray,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    batch, seq_len, _ = hidden_states.shape
    heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    head_dim = int(config["head_dim"])
    eps = float(config["rms_norm_eps"])
    rope_theta = float(config["rope_parameters"]["sliding_attention"]["rope_theta"])

    cos_table, sin_table = make_rope_tables(seq_len, head_dim, rope_theta)
    cos = cos_table[position_ids][:, :, None, :]
    sin = sin_table[position_ids][:, :, None, :]

    attn_in = rms_norm(hidden_states, weights["input_ln"], eps)
    q = (attn_in @ weights["q_w"]).reshape(batch, seq_len, heads, head_dim)
    k = (attn_in @ weights["k_w"]).reshape(batch, seq_len, kv_heads, head_dim)
    v = (attn_in @ weights["v_w"]).reshape(batch, seq_len, kv_heads, head_dim)

    q = rms_norm(q, weights["q_norm"], eps)
    k = rms_norm(k, weights["k_norm"], eps)
    v = rms_norm(v, None, eps)

    half = head_dim // 2
    q = q * cos + np.concatenate([-q[..., half:], q[..., :half]], axis=-1) * sin
    k = k * cos + np.concatenate([-k[..., half:], k[..., :half]], axis=-1) * sin

    q = np.transpose(q, (0, 2, 1, 3))
    k = np.transpose(k, (0, 2, 1, 3))
    v = np.transpose(v, (0, 2, 1, 3))

    q_per_kv = heads // kv_heads
    k = np.repeat(k, q_per_kv, axis=1)
    v = np.repeat(v, q_per_kv, axis=1)

    causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)
    attn_scores = q @ np.transpose(k, (0, 1, 3, 2))
    attn_probs = softmax(attn_scores + causal_mask[None, None, :, :], axis=-1)
    attn_ctx = attn_probs @ v
    attn_ctx = np.transpose(attn_ctx, (0, 2, 1, 3)).reshape(batch, seq_len, heads * head_dim)

    attn_out = attn_ctx @ weights["o_w"]
    attn_out = rms_norm(attn_out, weights["post_attn_ln"], eps)
    attn_residual = hidden_states + attn_out

    mlp_in = rms_norm(attn_residual, weights["pre_ffn_ln"], eps)
    mlp_gate = gelu_pytorch_tanh(mlp_in @ weights["gate_w"])
    mlp_up = mlp_in @ weights["up_w"]
    mlp_hidden = mlp_gate * mlp_up
    mlp_out = mlp_hidden @ weights["down_w"]
    mlp_out = rms_norm(mlp_out, weights["post_ffn_ln"], eps)

    hidden_states_out = (attn_residual + mlp_out) * weights["layer_scalar"].reshape(1, 1, 1)

    return {
        "q_rope": q,
        "k_rope": k,
        "attn_probs": attn_probs,
        "hidden_states_out": hidden_states_out,
        "cos_table": cos_table,
        "sin_table": sin_table,
        "neg_sin_table": -sin_table,
        "causal_mask": causal_mask.reshape(1, 1, seq_len, seq_len),
    }


def load_layer_weights(loader: SafeTensorLoader) -> dict[str, np.ndarray]:
    prefix = f"model.language_model.layers.{LAYER_INDEX}"
    return {
        "input_ln": loader.load(f"{prefix}.input_layernorm.weight"),
        "post_attn_ln": loader.load(f"{prefix}.post_attention_layernorm.weight"),
        "pre_ffn_ln": loader.load(f"{prefix}.pre_feedforward_layernorm.weight"),
        "post_ffn_ln": loader.load(f"{prefix}.post_feedforward_layernorm.weight"),
        "layer_scalar": loader.load(f"{prefix}.layer_scalar"),
        "q_norm": loader.load(f"{prefix}.self_attn.q_norm.weight"),
        "k_norm": loader.load(f"{prefix}.self_attn.k_norm.weight"),
        "q_w": loader.load(f"{prefix}.self_attn.q_proj.weight").T.copy(),
        "k_w": loader.load(f"{prefix}.self_attn.k_proj.weight").T.copy(),
        "v_w": loader.load(f"{prefix}.self_attn.v_proj.weight").T.copy(),
        "o_w": loader.load(f"{prefix}.self_attn.o_proj.weight").T.copy(),
        "gate_w": loader.load(f"{prefix}.mlp.gate_proj.weight").T.copy(),
        "up_w": loader.load(f"{prefix}.mlp.up_proj.weight").T.copy(),
        "down_w": loader.load(f"{prefix}.mlp.down_proj.weight").T.copy(),
    }


def build_module(config: dict[str, Any], seq_len: int) -> cera.Module:
    hidden = int(config["hidden_size"])
    heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    head_dim = int(config["head_dim"])
    mlp = int(config["intermediate_size"])
    eps = float(config["rms_norm_eps"])
    batch = 1

    mod = cera.module("gemma_decoder_block")
    hidden_states = mod.input("hidden_states", cera.TensorSpec([batch, seq_len, hidden], "float32"))
    position_ids = mod.input("position_ids", cera.TensorSpec([batch, seq_len], "int64"))

    def param(name: str, shape: list[int]):
        return mod.param(name, cera.TensorSpec(shape, "float32"))

    def slice_last(value, start: int, stop: int, name: str, rank: int):
        slices = [[0, None, 1] for _ in range(rank)]
        slices[-1] = [start, stop, 1]
        return cera.ops.slice(value, slices=slices, name=name)

    input_ln = param("input_ln", [hidden])
    post_attn_ln = param("post_attn_ln", [hidden])
    pre_ffn_ln = param("pre_ffn_ln", [hidden])
    post_ffn_ln = param("post_ffn_ln", [hidden])
    layer_scalar = param("layer_scalar", [1])
    q_norm = param("q_norm", [head_dim])
    k_norm = param("k_norm", [head_dim])
    q_w = param("q_w", [hidden, heads * head_dim])
    k_w = param("k_w", [hidden, kv_heads * head_dim])
    v_w = param("v_w", [hidden, kv_heads * head_dim])
    o_w = param("o_w", [heads * head_dim, hidden])
    gate_w = param("gate_w", [hidden, mlp])
    up_w = param("up_w", [hidden, mlp])
    down_w = param("down_w", [mlp, hidden])
    cos_table = param("cos_table", [seq_len, head_dim])
    sin_table = param("sin_table", [seq_len, head_dim])
    neg_sin_table = param("neg_sin_table", [seq_len, head_dim])
    causal_mask = param("causal_mask", [1, 1, seq_len, seq_len])

    cos = cera.ops.embedding(position_ids, cos_table, name="cos_lookup")
    cos = cera.ops.reshape(cos, shape=[batch, seq_len, 1, head_dim], name="cos")
    sin = cera.ops.embedding(position_ids, sin_table, name="sin_lookup")
    sin = cera.ops.reshape(sin, shape=[batch, seq_len, 1, head_dim], name="sin")
    neg_sin = cera.ops.embedding(position_ids, neg_sin_table, name="neg_sin_lookup")
    neg_sin = cera.ops.reshape(neg_sin, shape=[batch, seq_len, 1, head_dim], name="neg_sin")

    attn_in = cera.ops.rms_norm(hidden_states, eps=eps, name="input_layernorm.norm")
    attn_in = cera.ops.mul(attn_in, input_ln, name="input_layernorm.scale")

    q = cera.ops.matmul(attn_in, q_w, name="q_proj")
    k = cera.ops.matmul(attn_in, k_w, name="k_proj")
    v = cera.ops.matmul(attn_in, v_w, name="v_proj")

    q = cera.ops.reshape(q, shape=[batch, seq_len, heads, head_dim], name="q.reshape")
    k = cera.ops.reshape(k, shape=[batch, seq_len, kv_heads, head_dim], name="k.reshape")
    v = cera.ops.reshape(v, shape=[batch, seq_len, kv_heads, head_dim], name="v.reshape")

    q = cera.ops.rms_norm(q, eps=eps, name="q_norm.norm")
    q = cera.ops.mul(q, q_norm, name="q_norm.scale")
    k = cera.ops.rms_norm(k, eps=eps, name="k_norm.norm")
    k = cera.ops.mul(k, k_norm, name="k_norm.scale")
    v = cera.ops.rms_norm(v, eps=eps, name="v_norm")

    half = head_dim // 2
    q1 = slice_last(q, 0, half, "q.first", 4)
    q2 = slice_last(q, half, head_dim, "q.second", 4)
    k1 = slice_last(k, 0, half, "k.first", 4)
    k2 = slice_last(k, half, head_dim, "k.second", 4)
    cos1 = slice_last(cos, 0, half, "cos.first", 4)
    cos2 = slice_last(cos, half, head_dim, "cos.second", 4)
    sin2 = slice_last(sin, half, head_dim, "sin.second", 4)
    neg_sin1 = slice_last(neg_sin, 0, half, "neg_sin.first", 4)

    q_left = cera.ops.add(
        cera.ops.mul(q1, cos1, name="q.left.a"),
        cera.ops.mul(q2, neg_sin1, name="q.left.b"),
        name="q.left",
    )
    q_right = cera.ops.add(
        cera.ops.mul(q2, cos2, name="q.right.a"),
        cera.ops.mul(q1, sin2, name="q.right.b"),
        name="q.right",
    )
    k_left = cera.ops.add(
        cera.ops.mul(k1, cos1, name="k.left.a"),
        cera.ops.mul(k2, neg_sin1, name="k.left.b"),
        name="k.left",
    )
    k_right = cera.ops.add(
        cera.ops.mul(k2, cos2, name="k.right.a"),
        cera.ops.mul(k1, sin2, name="k.right.b"),
        name="k.right",
    )
    q = cera.ops.concat(q_left, q_right, axis=3, name="q_rope")
    k = cera.ops.concat(k_left, k_right, axis=3, name="k_rope")

    q_per_kv = heads // kv_heads
    if q_per_kv != 2:
        raise ValueError("This harness currently targets Gemma 4 sliding-attention layers with q_per_kv == 2")

    k = cera.ops.reshape(k, shape=[batch, seq_len, kv_heads, 1, head_dim], name="k.repeat.reshape")
    k = cera.ops.concat(k, k, axis=3, name="k.repeat.concat")
    k = cera.ops.reshape(k, shape=[batch, seq_len, heads, head_dim], name="k.repeat.out")

    v = cera.ops.reshape(v, shape=[batch, seq_len, kv_heads, 1, head_dim], name="v.repeat.reshape")
    v = cera.ops.concat(v, v, axis=3, name="v.repeat.concat")
    v = cera.ops.reshape(v, shape=[batch, seq_len, heads, head_dim], name="v.repeat.out")

    q = cera.ops.transpose(q, axes=[0, 2, 1, 3], name="q.transpose")
    k = cera.ops.transpose(k, axes=[0, 2, 1, 3], name="k.transpose")
    v = cera.ops.transpose(v, axes=[0, 2, 1, 3], name="v.transpose")
    k_t = cera.ops.transpose(k, axes=[0, 1, 3, 2], name="k.transpose_t")

    attn_scores = cera.ops.matmul(q, k_t, name="attn.scores")
    attn_scores = cera.ops.add(attn_scores, causal_mask, name="attn.masked")
    attn_probs = cera.ops.softmax(attn_scores, axis=-1, name="attn.probs")
    attn_ctx = cera.ops.matmul(attn_probs, v, name="attn.context")
    attn_ctx = cera.ops.transpose(attn_ctx, axes=[0, 2, 1, 3], name="attn.context_t")
    attn_ctx = cera.ops.reshape(attn_ctx, shape=[batch, seq_len, heads * head_dim], name="attn.context_merge")

    attn_out = cera.ops.matmul(attn_ctx, o_w, name="o_proj")
    attn_out = cera.ops.rms_norm(attn_out, eps=eps, name="post_attn_ln.norm")
    attn_out = cera.ops.mul(attn_out, post_attn_ln, name="post_attn_ln.scale")
    attn_residual = cera.ops.add(hidden_states, attn_out, name="attn_residual")

    mlp_in = cera.ops.rms_norm(attn_residual, eps=eps, name="pre_ffn_ln.norm")
    mlp_in = cera.ops.mul(mlp_in, pre_ffn_ln, name="pre_ffn_ln.scale")
    mlp_gate = cera.ops.matmul(mlp_in, gate_w, name="gate_proj")
    mlp_gate = cera.ops.gelu(mlp_gate, name="gate_act")
    mlp_up = cera.ops.matmul(mlp_in, up_w, name="up_proj")
    mlp_hidden = cera.ops.mul(mlp_gate, mlp_up, name="mlp.mul")
    mlp_out = cera.ops.matmul(mlp_hidden, down_w, name="down_proj")
    mlp_out = cera.ops.rms_norm(mlp_out, eps=eps, name="post_ffn_ln.norm")
    mlp_out = cera.ops.mul(mlp_out, post_ffn_ln, name="post_ffn_ln.scale")

    hidden_states_out = cera.ops.add(attn_residual, mlp_out, name="decoder_residual")
    hidden_states_out = cera.ops.mul(hidden_states_out, layer_scalar, name="layer_scalar.mul")
    mod.output("hidden_states_out", hidden_states_out)
    return mod


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    config = read_text_config()
    loader = SafeTensorLoader(MODEL_DIR)
    weights = load_layer_weights(loader)

    rng = np.random.default_rng(args.seed)
    hidden = int(config["hidden_size"])
    hidden_states = rng.standard_normal((1, args.seq_len, hidden), dtype=np.float32)
    position_ids = np.arange(args.seq_len, dtype=np.int64)[None, :]

    reference = build_reference(weights, hidden_states, position_ids, config)
    bound_weights = dict(weights)
    bound_weights["cos_table"] = reference["cos_table"]
    bound_weights["sin_table"] = reference["sin_table"]
    bound_weights["neg_sin_table"] = reference["neg_sin_table"]
    bound_weights["causal_mask"] = reference["causal_mask"]

    session = cera.connect(target="local", workdir="./runs")
    health = session.health()
    capabilities = session.capabilities()
    target_info = session.target_info()

    mod = build_module(config, args.seq_len)
    mod.bind_weights(bound_weights)

    interface = mod.interface()
    summary = mod.summary()
    graph = mod.graph("logical")

    if args.dump_json:
        (results_dir / "interface.json").write_text(json.dumps(interface.to_json(), indent=2))
        (results_dir / "summary.json").write_text(json.dumps(summary.to_json(), indent=2))
        (results_dir / "graph.json").write_text(json.dumps(graph.to_json(), indent=2))

    print("health:", health.to_json())
    print("capabilities:", capabilities.to_json())
    print("target_info:", target_info.to_json())
    print("interface:", interface)
    print("summary:", summary)
    print("graph_nodes:", len(graph.nodes))

    debug = cera.DebugConfig(runtime_trace=True, tensor_dumps_enabled=True)
    for node in ["q_rope", "k_rope", "attn.probs", "layer_scalar.mul"]:
        debug.dump_tensor(node, port="out")

    build = cera.compile(mod, target=session, options=cera.CompileOptions(debug=True, emit_workdir=True))
    print("build_status:", build.status())
    print("build_workdir:", build.workdir().path)
    if not build.ok:
        print("build_errors:", build.errors())
        print("build_logs:", build.logs())
        return 1

    artifact = build.artifact()
    run = artifact.run(
        inputs={
            "hidden_states": cera.tensor(hidden_states),
            "position_ids": cera.tensor(position_ids),
        },
        debug=debug,
        options=cera.RunOptions(profile=True, debug=True),
    )
    print("run_status:", run.status())
    print("run_workdir:", run.workdir().path)
    if not run.ok:
        print("run_errors:", run.errors())
        return 1

    actual = run.outputs()["hidden_states_out"]
    expected = cera.tensor(reference["hidden_states_out"])
    comparison = cera.compare(actual, expected, atol=1e-4, rtol=1e-4)
    summary_cmp = comparison.summary()
    max_abs = cera.max_abs_error(actual, expected)
    cera.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    dump_refs = run.tensor_dumps().list()
    attn_prob_error = None
    for dump in dump_refs:
        if dump.node == "attn.probs":
            attn_prob_error = float(np.max(np.abs(np.load(dump.file_path) - reference["attn_probs"])))
            break

    result = {
        "layer_index": LAYER_INDEX,
        "layer_type": config["layer_types"][LAYER_INDEX],
        "hf_source_path": str(HF_SOURCE_PATH),
        "health": health.to_json(),
        "capabilities": capabilities.to_json(),
        "target_info": target_info.to_json(),
        "build_status": build.status(),
        "build_workdir": build.workdir().path,
        "run_status": run.status(),
        "run_workdir": run.workdir().path,
        "comparison": summary_cmp.to_json(),
        "max_abs_error": max_abs,
        "attn_probs_max_abs_error": attn_prob_error,
        "trace_event_count": len(run.trace().events()),
        "dump_count": len(dump_refs),
        "profile": run.profile().summary().to_json(),
    }
    (results_dir / "last_run.json").write_text(json.dumps(result, indent=2))

    print("comparison:", summary_cmp.to_json())
    print("max_abs_error:", max_abs)
    print("attn_probs_max_abs_error:", attn_prob_error)
    print("trace_event_count:", result["trace_event_count"])
    print("dump_count:", result["dump_count"])
    print("profile:", result["profile"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
