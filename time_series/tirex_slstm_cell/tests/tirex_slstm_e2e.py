#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TiRex block0 sLSTM E2E: replace torch recurrent scan with custom NPU op.

Loads real NX-AI/TiRex, builds real hidden from MTO data, extracts the sLSTM
cell tensors (recurrent kernel, bias, gate projections), runs:
  (1) correctness: custom-op h-sequence vs fp32 torch reference scan (same math)
  (2) latency: torch cell scan vs custom op; and full sLSTM layer
      (gate-proj + scan + group_norm) torch vs custom.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tirex
import torch
from tirex.models.slstm.cell import sLSTMCellTorch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from time_series.common import recurrent_e2e


ROOT = "/home/ql2025/work/tslib_cann_ops_dev/build/msopgen_tirex_slstm_cell/build_out"
DATA_PATH = "/root/sixseven/knowledge_engineer/MTO_cleaned_116_merged.csv"
TARGET_COL = "MTO_13-AI-11403F.PV"

OPERATOR = recurrent_e2e.FusedScan(ROOT, "aclnnTirexSlstmCell", 6)


def custom_cell(inp, recurrent_weights, bias, init):
    """Run the FP32 sLSTM cell on gates packed in [i, f, z, o] order."""
    inp = inp.contiguous()
    recurrent_weights = recurrent_weights.contiguous()
    bias = bias.contiguous()
    init = init.contiguous()
    batch_size, seq_len, gate_width = inp.shape
    hidden_size = gate_width // 4
    out = torch.zeros(batch_size, seq_len, hidden_size, device=recurrent_e2e.DEVICE)
    final = torch.zeros(4, batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    OPERATOR.run(inp, recurrent_weights, bias, init, out, final)
    return out, final


def ref_scan(inp, recurrent_weights, bias, heads):
    """fp32 torch reference scan matching the op math. inp[B,S,4H] order [i,f,z,o]."""
    batch_size, seq_len, gate_width = inp.shape
    hidden_size = gate_width // 4
    hd = hidden_size // heads
    c = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    n = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    m = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    h = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    outs = []
    for s in range(seq_len):
        ry = torch.einsum(
            "bhk,hkj->bhj", h.view(batch_size, heads, hd), recurrent_weights
        )  # [B, heads, 4hd]
        ry = (
            ry.view(batch_size, heads, 4, hd)
            .permute(0, 2, 1, 3)
            .reshape(batch_size, 4 * hidden_size)
        )  # [i,f,z,o] gate-major
        raw = (inp[:, s, :] + ry + bias).view(batch_size, 4, hidden_size)
        iraw, fraw, zraw, oraw = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
        logfplusm = m + F.logsigmoid(torch.clamp(fraw, max=15.0))
        mnew = iraw if s == 0 else torch.maximum(iraw, logfplusm)
        igate = torch.minimum(torch.exp(iraw - mnew), torch.ones_like(iraw))
        fgate = torch.minimum(torch.exp(logfplusm - mnew), torch.ones_like(iraw))
        zgate = torch.tanh(zraw)
        ogate = torch.sigmoid(oraw)
        cnew = fgate * c + igate * zgate
        nnew = fgate * n + igate
        denom = torch.where(nnew == 0.0, torch.full_like(nnew, 1e-6), nnew)
        hnew = ogate * cnew / denom
        c, n, m, h = cnew, nnew, mnew, hnew
        outs.append(hnew.unsqueeze(1))
    return torch.cat(outs, dim=1)  # [B, S, H]


def make_setup():
    """Build the first block's input from finite windows of the MTO series."""
    df = pd.read_csv(DATA_PATH)
    series = df[TARGET_COL].to_numpy(np.float32)
    series = (series - np.nanmean(series)) / (np.nanstd(series) + 1e-6)
    rows = []
    for start in range(0, len(series) - 524, 12):
        stop = start + 512
        window = series[start:stop]
        if np.isfinite(window).all():
            rows.append(window.astype(np.float32))
        if len(rows) >= 64:
            break

    context = torch.tensor(np.stack(rows), device=recurrent_e2e.DEVICE)
    model = tirex.load_model(
        "NX-AI/TiRex", device=recurrent_e2e.DEVICE, backend="torch"
    ).eval()
    # Match the model's fixed-length context at the forecast entry point.
    context_len = model.config.train_ctx_len
    context = context[..., -context_len:]
    pad_len = context_len - context.shape[-1]
    if pad_len > 0:
        padding = context.new_full((context.shape[0], pad_len), torch.nan)
        context = torch.cat((padding, context), dim=1)
    tokens, _ = model.tokenizer.input_transform(context)
    mask = torch.isnan(tokens).logical_not().to(tokens.dtype)
    tokens = torch.nan_to_num(tokens, nan=model.config.nan_mask_value)
    hidden = model.input_patch_embedding(torch.cat((tokens, mask), dim=2))
    return model, hidden


def _cell_weights(cell):
    # These names come from the TiRex checkpoint.
    raw_weights = cell.get_parameter("_recurrent_kernel_")
    raw_bias = cell.get_parameter("_bias_")
    layout = (cell.config.num_heads, cell.config.num_gates, cell.config.head_dim)
    recurrent_weights = raw_weights.float().contiguous()
    bias = raw_bias.reshape(layout).permute(1, 0, 2).reshape(-1).float().contiguous()
    return raw_weights, raw_bias, recurrent_weights, bias


def _benchmark_layer(layer, x, input_shape):
    cell = layer.slstm_cell
    batch_size, seq_len, _ = input_shape
    heads = cell.config.num_heads
    gates = cell.config.num_gates
    head_dim = cell.config.head_dim
    hidden_size = heads * head_dim

    with torch.no_grad():
        ig = layer.igate(x).float()
        fg = layer.fgate(x).float()
        zg = layer.zgate(x).float()
        og = layer.ogate(x).float()
        inp = torch.cat((ig, fg, zg, og), dim=-1).contiguous()
        raw_weights, raw_bias, recurrent_weights, bias = _cell_weights(cell)
        init = torch.zeros(4, batch_size, hidden_size, device=recurrent_e2e.DEVICE)
        recurrent_e2e.log_stdout(
            f"[tensors] inp={list(inp.shape)} R={list(recurrent_weights.shape)} bias={list(bias.shape)}"
        )

        out_c, _ = custom_cell(inp, recurrent_weights, bias, init)
        out_ref = ref_scan(inp, recurrent_weights, bias, heads)
        diff = (out_c - out_ref).abs().max().item()
        rel = diff / (out_ref.abs().max().item() + 1e-9)
        recurrent_e2e.log_stdout(
            f"[correct] custom-op vs fp32-torch-ref  max_diff={diff:.3e}  rel={rel:.3e}"
        )

        def torch_cell():
            # Preserve the torch scan's f, i, z, o gate order and time-major layout.
            gate_values = torch.cat((fg, ig, zg, og), dim=-1)
            gate_values = gate_values.reshape(
                batch_size, seq_len, gates, heads, head_dim
            ).transpose(0, 1)
            empty_state = gate_values.new_zeros(
                (cell.config.num_states, batch_size, hidden_size)
            )
            gate_values = gate_values.to(torch.bfloat16).reshape(
                seq_len, batch_size, -1
            )
            state = empty_state.to(torch.bfloat16)
            weights = raw_weights.to(torch.bfloat16)
            packed_bias = (
                raw_bias.float()
                .reshape(heads, gates, head_dim)
                .permute(1, 0, 2)
                .reshape(-1)
            )
            return sLSTMCellTorch.slstm_forward(
                gate_values, state, weights, packed_bias
            )

        ms_cell = recurrent_e2e.bench(torch_cell, warmup=1, repeat=5)
        ms_layer = recurrent_e2e.bench(
            lambda: layer(x, slstm_state=None), warmup=1, repeat=5
        )
        ms_op = recurrent_e2e.bench(
            lambda: custom_cell(inp, recurrent_weights, bias, init), warmup=3, repeat=20
        )

        def custom_layer():
            ig_proj, fg_proj = layer.igate(x), layer.fgate(x)
            zg_proj, og_proj = layer.zgate(x), layer.ogate(x)
            gate_values = torch.cat(
                (ig_proj.float(), fg_proj.float(), zg_proj.float(), og_proj.float()),
                dim=-1,
            ).contiguous()
            output, _ = custom_cell(gate_values, recurrent_weights, bias, init)
            per_head = (
                output.view(batch_size, seq_len, heads, head_dim)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            return (
                layer.group_norm(per_head)
                .transpose(1, 2)
                .reshape(batch_size, seq_len, hidden_size)
            )

        ms_clayer = recurrent_e2e.bench(custom_layer, warmup=3, repeat=20)

    return {
        "correctness_max_diff": diff,
        "correctness_rel": rel,
        "torch_cell_impl_ms": ms_cell,
        "torch_slstm_layer_ms": ms_layer,
        "custom_op_ms": ms_op,
        "custom_layer_ms": ms_clayer,
        "speedup_cell": ms_cell / ms_op,
        "speedup_layer": ms_layer / ms_clayer,
    }


def main():
    """Compare the TiRex torch cell and layer with their fused NPU counterparts."""
    model, hidden = make_setup()
    block = model.blocks[0]
    layer = block.slstm_layer
    cell = layer.slstm_cell
    batch_size, seq_len, embedding_dim = hidden.shape
    heads = cell.config.num_heads
    gates = cell.config.num_gates
    head_dim = cell.config.head_dim
    hidden_size = heads * head_dim
    x = block.norm_slstm(hidden)
    recurrent_e2e.log_stdout(
        f"[shape] B={batch_size} S={seq_len} D={embedding_dim} H={hidden_size} "
        f"heads={heads} gates={gates} hd={head_dim}"
    )

    result = {
        "shape": {"B": batch_size, "S": seq_len, "H": hidden_size, "heads": heads}
    }
    result.update(_benchmark_layer(layer, x, hidden.shape))
    recurrent_e2e.report_result(
        result, "/home/ql2025/work/tslib_cann_ops_dev/docs/tirex_slstm_e2e_results.json"
    )


if __name__ == "__main__":
    main()
