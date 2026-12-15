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
