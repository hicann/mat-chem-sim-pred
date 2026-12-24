// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Tiling / plan format shared by the MaceConvTpFused host code and kernels.
//
// Pure C syntax on purpose: the ASC compiler has no <cstdint> in its search path, so the
// fixed-width types are typedef'd here. The host code includes this header without MCT_DEVICE.
#pragma once

#ifdef MCT_DEVICE
#define MCT_FN __aicore__ inline
#else
#define MCT_FN static inline
#endif

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef unsigned long long u64;

constexpr u32 MCT_MUL = 128;                   // multiplicity (u lanes per edge)
constexpr u32 MCT_TILE = 4;                    // edges per tile
constexpr u32 MCT_LANES = MCT_TILE * MCT_MUL;  // vector width of one elementwise op
constexpr u32 MCT_MAX_D_IN = 3;                // max input irrep dim
constexpr u32 MCT_MAX_D_OUT = 7;               // max output irrep dim
constexpr u32 MCT_MAX_IN1 = 2;                 // max number of input blocks
constexpr u32 MCT_MAX_BLOCKS = 16;             // max number of output blocks (paths)
constexpr u32 MCT_MAX_PATHS = 16;
constexpr u32 MCT_MAX_N = MCT_MAX_D_IN * MCT_MAX_D_OUT;  // max coefficients per output block
constexpr u32 MCT_BCAST_CHUNK = 8;                       // coefficients per broadcast chunk
constexpr u32 MCT_PLAN_WORDS = 128;                      // plan buffer length in u32 words

// Upper bounds of the buffer geometry, checked by the host API.
constexpr u32 MCT_MAX_DIM_IN1 = MCT_MAX_IN1 * MCT_MUL * MCT_MAX_D_IN;
constexpr u32 MCT_MAX_DIM_OUT = MCT_MAX_BLOCKS * MCT_MUL * MCT_MAX_D_OUT;
constexpr u32 MCT_MAX_YT_LEN = MCT_MAX_BLOCKS * MCT_MAX_N;
constexpr u32 MCT_MAX_N_IDX =
    2 * (1 + 3 + 5 + 7) * MCT_MUL + (2 + 3) * MCT_MUL + 8 * MCT_MAX_BLOCKS * MCT_MAX_N + 2 * MCT_TILE * MCT_MAX_YT_LEN;

// index tensor (u32 byte offsets), see reference/reference.py build_index_table()
constexpr u32 MCT_IDX_A_LEN = (1 + 3 + 5 + 7) * MCT_MUL;  // planar -> interleaved, d_out = 1,3,5,7
constexpr u32 MCT_IDX_B_LEN = (1 + 3 + 5 + 7) * MCT_MUL;  // interleaved -> planar, d_out = 1,3,5,7
constexpr u32 MCT_OFF_A = 0;
constexpr u32 MCT_OFF_B = MCT_IDX_A_LEN;
constexpr u32 MCT_IDX_X_LEN = (2 + 3) * MCT_MUL;  // X[e][u] <- X[u*dIn + j], d_in = 2,3
constexpr u32 MCT_OFF_X = MCT_IDX_A_LEN + MCT_IDX_B_LEN;
constexpr u32 MCT_OFF_BCAST = MCT_OFF_X + MCT_IDX_X_LEN;
// per block: 8*n broadcast entries and 8*n partial-sum entries (n = d_out * d_in);
// then the two grad_Yt row tables of 4*kPad entries each
MCT_FN u32 MctKPad(u32 ytLen) { return (ytLen + 7U) / 8U * 8U; }

// Call after checking ytLen against MCT_MAX_YT_LEN.
MCT_FN u32 MctIndexWords(u32 ytLen) { return MCT_OFF_BCAST + 8U * ytLen + 2U * MCT_TILE * MctKPad(ytLen); }

// plan (u32 words):
//  0 nPaths | 1 nBlocks | 2 nIn1 | 3 dimIn1 | 4 dimOut | 5 ytLen | 6 mul | 7 nIdx | 8 nBcast | 9 kPad
//  10.. inDesc[j]  = {xOff, dIn}                                        (j < 2)
//  14.. block[k]   = {dOut, outOff, inBlk, wOff, ytOff, pathIdx, bcastOff}   (k < 16)
constexpr u32 MCT_PLAN_N_PATHS = 0;
constexpr u32 MCT_PLAN_N_BLOCKS = 1;
constexpr u32 MCT_PLAN_N_IN1 = 2;
constexpr u32 MCT_PLAN_DIM_IN1 = 3;
constexpr u32 MCT_PLAN_DIM_OUT = 4;
constexpr u32 MCT_PLAN_YT_LEN = 5;
constexpr u32 MCT_PLAN_MUL = 6;
constexpr u32 MCT_PLAN_N_IDX = 7;
constexpr u32 MCT_PLAN_N_BCAST = 8;
constexpr u32 MCT_PLAN_K_PAD = 9;
constexpr u32 MCT_PLAN_IN_DESC = 10;
constexpr u32 MCT_PLAN_BLOCK = 14;
constexpr u32 MCT_PLAN_BLOCK_WORDS = 7;

// Tiling written by the host API into the workspace. The plan buffer stays on the device, so the
// host cannot compare it with the caller's sizes; the kernels therefore re-check the geometry
// fields below against the plan words and compute nothing when they disagree.
struct MaceConvTpTiling
{
    u32 blockNum;
    u32 numEdges;
    u32 edgesPerCore;
    u32 dimIn1;
    u32 dimOut;
    u32 nPaths;
    u32 ytLen;
    u32 nIdx;
    u32 reserved[8];
};

MCT_FN u32 MctIdxOff(u32 d) { return d == 1 ? 0 : (d == 3 ? MCT_MUL : (d == 5 ? 4 * MCT_MUL : 9 * MCT_MUL)); }

MCT_FN u32 MctIdxXOff(u32 d) { return d == 2 ? 0 : 2 * MCT_MUL; }

MCT_FN u32 MctPad(u32 d)
{
    return (d + 1) & ~1u;  // even padding: one 128-float slot per irrep component
}

// CWE-129 fix: validate offsets on the same local snapshot used by Gather.
template <typename Table>
MCT_FN bool MctOffsetsValid(Table& ix, u32 first, u32 count, u32 sourceWords)
{
    for (u32 i = 0; i < count; ++i)
    {
        const u32 offset = ix.GetValue(first + i);
        if ((offset & 3U) != 0 || offset / 4U >= sourceWords) return false;
    }
    return true;
}

template <typename Table>
MCT_FN bool MctHeaderValid(Table& pl, u32 inputs, u32 dimIn, u32 dimOut, u32 paths, u32 ytLen, u32 nIdx)
{
    if (inputs == 0 || inputs > MCT_MAX_IN1 || paths == 0 || paths > MCT_MAX_PATHS ||
        ytLen == 0 || ytLen > MCT_MAX_YT_LEN || nIdx != MctIndexWords(ytLen) ||
        pl.GetValue(MCT_PLAN_N_BLOCKS) != paths || pl.GetValue(MCT_PLAN_N_PATHS) != paths ||
        pl.GetValue(MCT_PLAN_MUL) != MCT_MUL || pl.GetValue(MCT_PLAN_DIM_IN1) != dimIn ||
        pl.GetValue(MCT_PLAN_DIM_OUT) != dimOut || pl.GetValue(MCT_PLAN_YT_LEN) != ytLen ||
        pl.GetValue(MCT_PLAN_N_IDX) != nIdx || pl.GetValue(MCT_PLAN_N_BCAST) != 8U * ytLen ||
        pl.GetValue(MCT_PLAN_K_PAD) != MctKPad(ytLen)) return false;
    return true;
}

template <typename Table>
MCT_FN bool MctInputsValid(Table& pl, Table& ix, u32 inputs, u32 dimIn)
{
    u32 inputEnd = 0;
    for (u32 j = 0; j < inputs; ++j)
    {
        const u32 start = pl.GetValue(MCT_PLAN_IN_DESC + 2 * j);
        const u32 d = pl.GetValue(MCT_PLAN_IN_DESC + 2 * j + 1);
        if ((d != 1 && d != 3) || start < inputEnd || start > dimIn || d * MCT_MUL > dimIn - start) return false;
        inputEnd = start + d * MCT_MUL;
        if (d == 3 && (!MctOffsetsValid(ix, MCT_OFF_X + MctIdxXOff(d), d * MCT_MUL, d * MCT_MUL) ||
                       !MctOffsetsValid(ix, MCT_OFF_A + MctIdxOff(d), d * MCT_MUL, d * MCT_MUL))) return false;
    }

    return true;
}

template <typename Table>
MCT_FN bool MctBlocksValid(Table& pl, Table& ix, u32 inputs, u32 paths, u32 dimOut, u32 ytLen)
{
    u32 output = 0, coeff = 0, seen = 0, checked = 0;
    for (u32 k = 0; k < paths; ++k)
    {
        const u32 base = MCT_PLAN_BLOCK + MCT_PLAN_BLOCK_WORDS * k;
        const u32 d = pl.GetValue(base);
        const u32 slot = pl.GetValue(base + 2);
        const u32 path = pl.GetValue(base + 5);
        if (slot >= inputs || d > MCT_MAX_D_OUT || (d & 1U) == 0 || path >= paths || (seen & (1U << path)) ||
            pl.GetValue(base + 1) != output || pl.GetValue(base + 3) != path * MCT_MUL ||
            pl.GetValue(base + 4) != coeff || pl.GetValue(base + 6) != 8U * coeff) return false;
        seen |= 1U << path;
        output += d * MCT_MUL;
        coeff += d * pl.GetValue(MCT_PLAN_IN_DESC + 2 * slot + 1);
        if (d > 1 && !(checked & (1U << d)))
        {
            if (!MctOffsetsValid(ix, MCT_OFF_A + MctIdxOff(d), d * MCT_MUL, d * MCT_MUL) ||
                !MctOffsetsValid(ix, MCT_OFF_B + MctIdxOff(d), d * MCT_MUL, d * MCT_MUL)) return false;
            checked |= 1U << d;
        }
    }
    return output == dimOut && coeff == ytLen;
}

template <typename Table>
MCT_FN bool MctPlanValid(Table& pl, Table& ix, u32 dimIn, u32 dimOut, u32 paths, u32 ytLen, u32 nIdx)
{
    const u32 inputs = pl.GetValue(MCT_PLAN_N_IN1);
    return MctHeaderValid(pl, inputs, dimIn, dimOut, paths, ytLen, nIdx) &&
           MctInputsValid(pl, ix, inputs, dimIn) && MctBlocksValid(pl, ix, inputs, paths, dimOut, ytLen) &&
           MctOffsetsValid(ix, MCT_OFF_BCAST, 8U * ytLen, MCT_TILE * ytLen) &&
           MctOffsetsValid(ix, MCT_OFF_BCAST + 8U * ytLen, 2U * MCT_TILE * MctKPad(ytLen), 8U * ytLen);
}
