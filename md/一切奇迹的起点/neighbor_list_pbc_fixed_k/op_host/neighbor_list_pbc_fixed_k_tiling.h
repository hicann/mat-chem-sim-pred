/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_HOST_TILING_H
#define QIJI_NL_HOST_TILING_H

#include <cstddef>
#include <cstdint>

namespace qiji_nl_host {

struct NlPbcTilingParam {
    int64_t num_batches;
    int64_t num_atoms;
    int64_t top_k;
    float r_cut;
    int64_t aic_blocks;
    int32_t grid_chunks;
    uint32_t regime;
    uint64_t workspace_bytes;
};

inline int64_t ClampNlRange(int64_t val, int64_t lo, int64_t hi) {
    if (val < lo) {
        return lo;
    }
    if (val > hi) {
        return hi;
    }
    return val;
}

inline bool SafeMulU64(uint64_t a, uint64_t b, uint64_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool ComputeGridWorkspaceBytes(
    int64_t atoms, int64_t grid_workers, int32_t chunks, uint64_t& ws_bytes) {
    if (grid_workers == 0 || grid_workers < 0 || chunks <= 0 || atoms <= 0) {
        ws_bytes = 0;
        return false;
    }
    int64_t atoms_per_w = (grid_workers == 0) ? 0 : ((atoms + grid_workers - 1) / grid_workers);
    int64_t aligned_atoms = ((atoms + 31) & ~int64_t(31)) + 4096;
    int64_t defer_cap = (atoms_per_w * 2 > 2048) ? (atoms_per_w * 2) : 2048;
    uint64_t w_chunks = 0;
    uint64_t pcnt_words = 0;
    uint64_t atom_words = 0;
    uint64_t defer_row = 0;
    uint64_t defer_words = 0;
    if (!SafeMulU64(static_cast<uint64_t>(grid_workers), static_cast<uint64_t>(chunks), w_chunks)) {
        return false;
    }
    if (!SafeMulU64(w_chunks, 64ULL, pcnt_words)) {
        return false;
    }
    if (!SafeMulU64(static_cast<uint64_t>(aligned_atoms), 9ULL, atom_words)) {
        return false;
    }
    if (!SafeMulU64(static_cast<uint64_t>(defer_cap), 3ULL, defer_row)) {
        return false;
    }
    if (!SafeMulU64(static_cast<uint64_t>(grid_workers), defer_row, defer_words)) {
        return false;
    }
    uint64_t fixed_words = 32768ULL + 32ULL + static_cast<uint64_t>(grid_workers) * 8ULL + 4096ULL;
    uint64_t total_words = pcnt_words + atom_words + fixed_words + defer_words;
    return SafeMulU64(total_words, sizeof(uint32_t), ws_bytes);
}

inline void PlanSmallAtomRegime(
    int64_t batches, int64_t atoms, int64_t top_k,
    int64_t die_aic, int64_t die_aiv, NlPbcTilingParam& out) {
    if (atoms <= 1) {
        if (batches == 1 && top_k <= 64) {
            out.regime = 0u;
            out.aic_blocks = 1;
            return;
        }
        out.regime = 1u;
        out.aic_blocks = ClampNlRange((batches + 63) / 64, 1, die_aic);
        return;
    }
    if (batches <= die_aiv && atoms * top_k <= 4096) {
        if (batches == 1) {
            out.regime = (atoms <= 8) ? 2u : 3u;
            out.aic_blocks = (atoms <= 8) ? 1 : ((die_aic >= 2) ? 2 : 1);
            return;
        }
        out.regime = 4u;
        out.aic_blocks = (batches + 1) / 2;
        return;
    }
    int64_t workers = ClampNlRange(batches, 1, die_aiv);
    out.regime = 5u;
    out.aic_blocks = (workers + 1) / 2;
}

inline bool PlanMediumAndGridRegime(
    int64_t batches, int64_t atoms, int64_t top_k,
    int64_t die_aiv, int64_t chip_aiv, NlPbcTilingParam& out) {
    if (atoms <= 128) {
        if (batches * atoms <= 128) {
            int64_t row_tile = (top_k >= 64) ? 4 : 6;
            int64_t lane_cap = (die_aiv >= 40) ? (die_aiv / 2) : die_aiv;
            int64_t workers = ClampNlRange(batches * ((atoms + row_tile - 1) / row_tile), 1, lane_cap);
            out.regime = 6u;
            out.aic_blocks = (workers + 1) / 2;
            return true;
        }
        int64_t workers = ClampNlRange(batches * ((atoms + 1) / 2), 2, chip_aiv);
        out.regime = 7u;
        out.aic_blocks = (workers + 1) / 2;
        return true;
    }
    if (atoms <= 2048) {
        int64_t workers = ClampNlRange(batches * atoms, 1, die_aiv);
        out.regime = 8u;
        out.aic_blocks = (workers + 1) / 2;
        return true;
    }
    int64_t grid_workers = ClampNlRange(chip_aiv, 2, 40) & ~int64_t(1);
    int64_t atoms_per_w = (atoms + grid_workers - 1) / grid_workers;
    int32_t chunks = static_cast<int32_t>((atoms_per_w + 3071) / 3072);
    if (chunks < 1) {
        chunks = 1;
    }
    out.regime = 9u;
    out.aic_blocks = grid_workers / 2;
    out.grid_chunks = chunks;
    return ComputeGridWorkspaceBytes(atoms, grid_workers, chunks, out.workspace_bytes);
}

inline bool ComputeNlPbcTiling(
    int64_t num_batches, int64_t num_atoms, int64_t top_k,
    float r_cut, int64_t core_count, NlPbcTilingParam& out) {
    if (num_batches <= 0 || num_atoms <= 0 || top_k <= 0 || r_cut <= 0.0f) {
        return false;
    }
    if (top_k > 128) {
        return false;
    }
    out.num_batches = num_batches;
    out.num_atoms = num_atoms;
    out.top_k = top_k;
    out.r_cut = r_cut;
    out.aic_blocks = 1;
    out.grid_chunks = 1;
    out.regime = 0u;
    out.workspace_bytes = 0u;
    int64_t active_aic = (core_count > 0) ? core_count : 1;
    int64_t die_aic = (active_aic > 10) ? 10 : active_aic;
    int64_t die_aiv = die_aic * 2;
    int64_t chip_aiv = active_aic * 2;
    if (num_atoms <= 16) {
        PlanSmallAtomRegime(num_batches, num_atoms, top_k, die_aic, die_aiv, out);
        return true;
    }
    return PlanMediumAndGridRegime(num_batches, num_atoms, top_k, die_aiv, chip_aiv, out);
}

}

#endif
