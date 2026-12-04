# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
PyPTO kernel: CrysFormer attention and transformer operators.

Port of DAO's AttentionLayer and TransformerBlock from dao/model/crysformer.py.
Dense (fully-connected graph) attention over N×N pairwise interactions, with
multi-head support and edge-conditioned key/value biases via lattice inner
products and fractional-coordinate differences.
"""

__all__ = [
    "crysformer_attention", "crysformer_attention_np",
    "softmax_np", "transformer_block", "transformer_block_np",
]

import logging
import sys
from inspect import Parameter, Signature
from numbers import Integral
from typing import NamedTuple, Union

import numpy as np
import pypto as pt
import torch

LOGGER = logging.getLogger(__name__)


class _AttentionWeights(NamedTuple):
    w_q: Union[np.ndarray, torch.Tensor]
    w_k: Union[np.ndarray, torch.Tensor]
    w_v: Union[np.ndarray, torch.Tensor]
    w_ek: Union[np.ndarray, torch.Tensor]
    w_ev: Union[np.ndarray, torch.Tensor]
    w_o: Union[np.ndarray, torch.Tensor]


class _FeedForwardWeights(NamedTuple):
    w_ffn1: Union[np.ndarray, torch.Tensor]
    b_ffn1: Union[np.ndarray, torch.Tensor]
    w_ffn2: Union[np.ndarray, torch.Tensor]
    b_ffn2: Union[np.ndarray, torch.Tensor]
    gate_attn: Union[np.ndarray, torch.Tensor]
    gate_ffn: Union[np.ndarray, torch.Tensor]


_INPUT_NAMES = ("node_features", "frac_coords", "lattice")
_ATTENTION_NAMES = ("W_q", "W_k", "W_v", "W_ek", "W_ev", "W_o")
_FEED_FORWARD_NAMES = ("W_ffn1", "b_ffn1", "W_ffn2", "b_ffn2", "gate_attn", "gate_ffn")
_DEVICE_OUTPUT_NAMES = ("out", "hidden_dim", "num_heads")


def _call_signature(names, default_heads=Parameter.empty):
    parameters = [Parameter(name, Parameter.POSITIONAL_OR_KEYWORD) for name in names]
    parameters[-1] = parameters[-1].replace(default=default_heads)
    return Signature(parameters)


_ATTENTION_CALL = _call_signature(_INPUT_NAMES + _ATTENTION_NAMES + _DEVICE_OUTPUT_NAMES)
_TRANSFORMER_CALL = _call_signature(_INPUT_NAMES + _ATTENTION_NAMES + _FEED_FORWARD_NAMES + _DEVICE_OUTPUT_NAMES)
_ATTENTION_REFERENCE_CALL = _call_signature(_INPUT_NAMES + _ATTENTION_NAMES + ("num_heads",), default_heads=4)
_TRANSFORMER_REFERENCE_CALL = _call_signature(
    _INPUT_NAMES + _ATTENTION_NAMES + _FEED_FORWARD_NAMES + ("num_heads",), default_heads=4,
)


def _call_arguments(signature, args, kwargs):
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    return bound.args


@pt.frontend.jit
def _attention_values(
    node_features: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    frac_coords: pt.Tensor([pt.DYNAMIC, 3], pt.DT_FP32),
    lattice: pt.Tensor([3, 3], pt.DT_FP32),
    w_q: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    w_k: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    w_v: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    w_ek: pt.Tensor([pt.DYNAMIC, 12], pt.DT_FP32),
    w_ev: pt.Tensor([pt.DYNAMIC, 12], pt.DT_FP32),
    out: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    num_heads: pt.Element(pt.DT_INT32),
):
    """Compute the shared edge-conditioned attention values before projection."""
    num_atoms, hidden_dim = out.shape
    head_dim = hidden_dim // num_heads

    pos_i = pt.unsqueeze(frac_coords, 1)
    pos_j = pt.unsqueeze(frac_coords, 0)
    frac_diff = (pos_j - pos_i) % 1.0

    lattice_ip = pt.einsum('ij,jk->ik', lattice, pt.reshape(lattice, [3, 3]))
    lattice_ip_flat = pt.reshape(lattice_ip, [9])

    ip_edges = pt.broadcast_to(
        pt.reshape(lattice_ip_flat, [1, 1, 9]), [num_atoms, num_atoms, 9])
    edge_feats = pt.concat([ip_edges, frac_diff], dim=-1)

    query = pt.matmul(node_features, w_q)
    node_key = pt.matmul(node_features, w_k)
    node_value = pt.matmul(node_features, w_v)

    edge_key = pt.einsum('ija,da->ijd', edge_feats, w_ek)
    edge_value = pt.einsum('ija,da->ijd', edge_feats, w_ev)

    total_key = pt.unsqueeze(node_key, 0) + edge_key
    total_value = pt.unsqueeze(node_value, 0) + edge_value

    query_heads = pt.reshape(query, [num_atoms, num_heads, head_dim])
    key_heads = pt.reshape(total_key, [num_atoms, num_atoms, num_heads, head_dim])
    value_heads = pt.reshape(total_value, [num_atoms, num_atoms, num_heads, head_dim])

    scale = pt.reciprocal(pt.sqrt(pt.cast(head_dim, pt.DT_FP32)))
    scores = pt.einsum('ihd,ijhd->ihj', query_heads, key_heads) * scale

    scores_max = pt.max(scores, dim=-1, keepdim=True)
    exp_scores = pt.exp(scores - scores_max)
    weights = exp_scores / pt.sum(exp_scores, dim=-1, keepdim=True)

    attn_out = pt.einsum('ihj,ijhd->ihd', weights, value_heads)
    attn_out = pt.reshape(attn_out, [num_atoms, hidden_dim])

    out[:] = attn_out


@pt.frontend.jit
def _project_attention(
    attn_out: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    w_o: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    out: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
):
    out[:] = pt.matmul(attn_out, w_o)


@pt.frontend.jit
def _transformer_residual(
    node_features: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    attn_values: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    w_o: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    w_ffn1: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    b_ffn1: pt.Tensor([pt.DYNAMIC], pt.DT_FP32),
    w_ffn2: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
    b_ffn2: pt.Tensor([pt.DYNAMIC], pt.DT_FP32),
    gate_attn: pt.Tensor([pt.DYNAMIC], pt.DT_FP32),
    gate_ffn: pt.Tensor([pt.DYNAMIC], pt.DT_FP32),
    out: pt.Tensor([pt.DYNAMIC, pt.DYNAMIC], pt.DT_FP32),
):
    attn_out = pt.matmul(attn_values, w_o)
    x = node_features + gate_attn * attn_out
    ffn_hidden = pt.matmul(x, w_ffn1) + b_ffn1
    ffn_act = pt.where(ffn_hidden > pt.zeros_like(ffn_hidden), ffn_hidden, pt.zeros_like(ffn_hidden))
    ffn_out = pt.matmul(ffn_act, w_ffn2) + b_ffn2
    out[:] = x + gate_ffn * ffn_out


def _device_attention(inputs, weights, hidden_dim, num_heads):
    node_features, frac_coords, lattice = inputs
    query_width = weights.w_q.shape[1]
    if isinstance(hidden_dim, torch.Tensor) and hidden_dim.device.type == "cpu":
        hidden_dim = hidden_dim.item()
    if isinstance(hidden_dim, Integral) and hidden_dim != query_width:
        raise ValueError("hidden_dim must match the query projection output width")
    attn_values = node_features.new_empty((node_features.shape[0], query_width))
    _attention_values(
        node_features, frac_coords, lattice, weights.w_q, weights.w_k, weights.w_v,
        weights.w_ek, weights.w_ev, attn_values, num_heads,
    )
    return attn_values


def crysformer_attention(*args, **kwargs):
    """Write dense multi-head attention to ``out`` using the original call signature.

    The attention width equals the query projection's output width. Callers may
    still pass that width as ``hidden_dim`` without reading it back from the device.
    """
    values = _call_arguments(_ATTENTION_CALL, args, kwargs)
    weights = _AttentionWeights(*values[3:9])
    out, hidden_dim, num_heads = values[9:]
    attn_values = _device_attention(values[:3], weights, hidden_dim, num_heads)
    _project_attention(attn_values, weights.w_o, out)


def transformer_block(*args, **kwargs):
    """Write attention and feed-forward gated residuals to ``out``."""
    values = _call_arguments(_TRANSFORMER_CALL, args, kwargs)
    weights = _AttentionWeights(*values[3:9])
    feed_forward = _FeedForwardWeights(*values[9:15])
    out, hidden_dim, num_heads = values[15:]
    attn_values = _device_attention(values[:3], weights, hidden_dim, num_heads)
    _transformer_residual(values[0], attn_values, weights.w_o, *feed_forward, out)


def softmax_np(x, axis=-1):
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _attention_reference(inputs, projections, num_heads):
    node_features, frac_coords, lattice = inputs
    w_q, w_k, w_v, w_ek, w_ev, w_o = projections
    num_atoms, hidden_dim = node_features.shape
    head_dim = hidden_dim // num_heads

    pos_i = np.expand_dims(frac_coords, 1)
    pos_j = np.expand_dims(frac_coords, 0)
    frac_diff = (pos_j - pos_i) % 1.0

    lattice_ip = lattice @ lattice.T
    lattice_ip_flat = lattice_ip.ravel()

    ip_edges = np.broadcast_to(
        lattice_ip_flat.reshape(1, 1, 9), (num_atoms, num_atoms, 9))
    edge_feats = np.concatenate([ip_edges, frac_diff], axis=-1)

    query = node_features @ w_q
    node_key = node_features @ w_k
    node_value = node_features @ w_v

    edge_key = np.einsum('ija,da->ijd', edge_feats, w_ek)
    edge_value = np.einsum('ija,da->ijd', edge_feats, w_ev)

    total_key = np.expand_dims(node_key, 0) + edge_key
    total_value = np.expand_dims(node_value, 0) + edge_value

    query_heads = query.reshape(num_atoms, num_heads, head_dim)
    key_heads = total_key.reshape(num_atoms, num_atoms, num_heads, head_dim)
    value_heads = total_value.reshape(num_atoms, num_atoms, num_heads, head_dim)

    scale = 1.0 / np.sqrt(head_dim)
    scores = np.einsum('ihd,ijhd->ihj', query_heads, key_heads) * scale

    weights = softmax_np(scores, axis=-1)

    attn_out = np.einsum('ihj,ijhd->ihd', weights, value_heads)
    attn_out = attn_out.reshape(num_atoms, hidden_dim)

    return attn_out @ w_o


def crysformer_attention_np(*args, **kwargs):
    """NumPy reference for CrysFormer attention."""
    values = _call_arguments(_ATTENTION_REFERENCE_CALL, args, kwargs)
    return _attention_reference(values[:3], _AttentionWeights(*values[3:9]), values[9])


def transformer_block_np(*args, **kwargs):
    """NumPy reference for the gated transformer block."""
    values = _call_arguments(_TRANSFORMER_REFERENCE_CALL, args, kwargs)
    weights = _AttentionWeights(*values[3:9])
    feed_forward = _FeedForwardWeights(*values[9:15])
    attn_out = _attention_reference(values[:3], weights, values[15])
    x = values[0] + feed_forward.gate_attn * attn_out
    hidden = x @ feed_forward.w_ffn1 + feed_forward.b_ffn1
    activated = np.maximum(hidden, 0.0)
    ffn_out = activated @ feed_forward.w_ffn2 + feed_forward.b_ffn2
    return x + feed_forward.gate_ffn * ffn_out


crysformer_attention.__signature__ = _ATTENTION_CALL
transformer_block.__signature__ = _TRANSFORMER_CALL
crysformer_attention_np.__signature__ = _ATTENTION_REFERENCE_CALL
transformer_block_np.__signature__ = _TRANSFORMER_REFERENCE_CALL


# Preserve imports from the original DAO bindings while using snake_case internally.
_LEGACY_CALLABLES = {
    "CrysFormerAttention": crysformer_attention,
    "TransformerBlock": transformer_block,
}
__all__.extend(_LEGACY_CALLABLES)


def __getattr__(name):
    if name in _LEGACY_CALLABLES:
        return _LEGACY_CALLABLES[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _random_weights(hidden_dim, seed=42):
    rng = np.random.RandomState(seed)
    w_q, w_k, w_v, w_o = [rng.randn(hidden_dim, hidden_dim).astype(np.float32) * 0.02 for _ in range(4)]
    w_ek, w_ev = [rng.randn(hidden_dim, 12).astype(np.float32) * 0.02 for _ in range(2)]
    return _AttentionWeights(w_q, w_k, w_v, w_ek, w_ev, w_o)


def _feed_forward_test_weights(hidden_dim):
    return _FeedForwardWeights(
        np.random.randn(hidden_dim, hidden_dim * 4).astype(np.float32) * 0.02,
        np.zeros(hidden_dim * 4, dtype=np.float32),
        np.random.randn(hidden_dim * 4, hidden_dim).astype(np.float32) * 0.02,
        np.zeros(hidden_dim, dtype=np.float32),
        np.ones(hidden_dim, dtype=np.float32) * 0.5,
        np.ones(hidden_dim, dtype=np.float32) * 0.5,
    )


def _attention_test_case():
    np.random.seed(42)
    hidden_dim = 64
    num_heads = 4
    num_atoms = 8
    features = np.random.randn(num_atoms, hidden_dim).astype(np.float32)
    coords = np.random.rand(num_atoms, 3).astype(np.float32)
    lattice = np.diag(np.full(3, 5.0, dtype=np.float32))
    return (features, coords, lattice), _random_weights(hidden_dim, seed=0), num_heads


def _run_attention_test(kernel, inputs, weights, num_heads):
    tensor_args = [torch.from_numpy(value).to("npu") for value in (*inputs, *weights)]
    num_atoms, hidden_dim = inputs[0].shape
    out = torch.zeros(num_atoms, hidden_dim, dtype=torch.float32, device="npu")
    kernel(*tensor_args, out, torch.tensor(hidden_dim, device="npu"), torch.tensor(num_heads, device="npu"))
    return out.cpu().numpy()


def _report_test(name, result, expected):
    err = np.abs(result - expected).max()
    status = "PASS" if err < 1e-3 else f"FAIL (err={err:.2e})"
    LOGGER.info("  %s: %s", name, status)


def test_crysformer_attention():
    inputs, weights, num_heads = _attention_test_case()
    result = _run_attention_test(crysformer_attention, inputs, weights, num_heads)
    expected = crysformer_attention_np(*inputs, *weights, num_heads=num_heads)
    _report_test("CrysFormerAttention", result, expected)


def test_transformer_block():
    inputs, weights, num_heads = _attention_test_case()
    transformer_weights = (*weights, *_feed_forward_test_weights(inputs[0].shape[1]))
    result = _run_attention_test(transformer_block, inputs, transformer_weights, num_heads)
    expected = transformer_block_np(*inputs, *transformer_weights, num_heads=num_heads)
    _report_test("TransformerBlock", result, expected)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    LOGGER.info("=" * 50)
    LOGGER.info("PyPTO Attention Ops — Tests")
    LOGGER.info("=" * 50)
    test_crysformer_attention()
    test_transformer_block()
    LOGGER.info("=" * 50)


if __name__ == "__main__":
    main()
