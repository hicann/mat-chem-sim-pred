// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Tiling / sizes shared by the MaceSymconFused host code and kernels.
//
// Pure C syntax on purpose: the ASC compiler has no <cstdint> in its search path, so the
// fixed-width types are typedef'd here. The host code includes this header without MST_DEVICE.
#pragma once

#ifdef MST_DEVICE
#define MST_FN __aicore__ inline
#else
#define MST_FN static inline
#endif

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
typedef int i32;

constexpr u32 MST_C = 128;                   // channels
constexpr u32 MST_ELL = 16;                  // irrep components per channel
constexpr u32 MST_TILE = 8;                  // rows per tile
constexpr u32 MST_LANES = MST_TILE * MST_C;  // vector lanes of one elementwise op
constexpr u32 MST_M1 = 16;                   // degree-1 monomials
constexpr u32 MST_M2 = 136;                  // degree-2 monomials (a <= b)
constexpr u32 MST_M3 = 816;                  // degree-3 monomials (a <= b <= c)
constexpr u32 MST_MT = MST_M1 + MST_M2 + MST_M3;
constexpr u32 MST_MAX_ELEM = 63;  // elements per plan; eoff holds one more entry
constexpr u32 MST_MAX_D_OUT = 3;  // output components per channel

// Written by the host API into the workspace. The coefficient tensor A is
// [nElem, dOut, MST_MT, MST_TILE, MST_C]: every (element, w, monomial) is one contiguous
// MST_LANES vector, already repeated for the rows of a tile.
struct MaceSymconTiling
{
    u32 blockNum;
    u32 numRows;
    u32 nElem;
    u32 dOut;
    u32 reserved[12];
};
