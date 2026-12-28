/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "kernel_operator.h"
#include "bucket_pack_mask_tiling.h"
#include "bpm_id_kernels.h"
#include "bpm_tiny_vg.h"
#include "bpm_tiny_direct.h"
#include "bpm_large_k4.h"
#include "bpm_large_k16.h"

extern "C" __global__ __aicore__ void bucket_noop() {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#endif
}

extern "C" __global__ __aicore__ void bucket_empty_tiny(GM_ADDR inverse, uint32_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunEmptyTiny(inverse, bytes);
#endif
}

extern "C" __global__ __aicore__ void bucket_empty_wide(GM_ADDR inverse, uint32_t B) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunEmptyWide(inverse, B);
#endif
}

extern "C" __global__ __aicore__ void bucket_id_tiny64_f32(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t meta) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunIdTiny64<4u>(seqs, offsets, packed, mask, inverse, caps, meta);
#endif
}

extern "C" __global__ __aicore__ void bucket_id_tiny64_f16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t meta) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunIdTiny64<2u>(seqs, offsets, packed, mask, inverse, caps, meta);
#endif
}

extern "C" __global__ __aicore__ void bucket_id_large_f32(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t dataBytes, uint64_t bcPack) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchIdLarge<4u>(seqs, offsets, packed, mask, inverse, caps, dataBytes, bcPack);
#endif
}

extern "C" __global__ __aicore__ void bucket_id_large_f16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t dataBytes, uint64_t bcPack) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchIdLarge<2u>(seqs, offsets, packed, mask, inverse, caps, dataBytes, bcPack);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_g1_f32(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyG1<4u>(seqs, offsets, packed, mask, inverse, caps, a0, a1);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_g1_f16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyG1<2u>(seqs, offsets, packed, mask, inverse, caps, a0, a1);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_vg64_k2_f32(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyVg64K2F32(seqs, offsets, packed, mask, inverse, caps, a0, a1);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_vg128_k2_f16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyVg128K2F16(seqs, offsets, packed, mask, inverse, caps, a0, a1);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_d_gk_f32(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps,
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyDirectGk<4u>(seqs, offsets, packed, mask, inverse, caps, a0, a1, a2, a3);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_d_gk_f16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps,
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyDirectGk<2u>(seqs, offsets, packed, mask, inverse, caps, a0, a1, a2, a3);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_vg_gk_f32(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyVgGk<4u>(seqs, offsets, packed, mask, inverse, caps, a0, a1);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_vg_gk_f16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyVgGk<2u>(seqs, offsets, packed, mask, inverse, caps, a0, a1);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_d_k4_f32(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps,
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyDirectK4<4u>(seqs, offsets, packed, mask, inverse, caps, a0, a1, a2, a3);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_d_k4_f16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps,
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmDispatchTinyDirectK4<2u>(seqs, offsets, packed, mask, inverse, caps, a0, a1, a2, a3);
#endif
}

extern "C" __global__ __aicore__ void bucket_tiny_k16_direct(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, PlanK16 p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunTinyK16Direct(seqs, offsets, packed, mask, inverse, caps, p);
#endif
}

extern "C" __global__ __aicore__ void bucket_large_k4_b1k_f32(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, LargeK4Plan p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunLargeK4B1K<4u>(seqs, offsets, packed, mask, inverse, caps, p);
#endif
}

extern "C" __global__ __aicore__ void bucket_large_k4_b1k_f16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, LargeK4Plan p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunLargeK4B1K<2u>(seqs, offsets, packed, mask, inverse, caps, p);
#endif
}

extern "C" __global__ __aicore__ void bucket_large_k4(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, LargeK4Plan p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunLargeK4(seqs, offsets, packed, mask, inverse, caps, p);
#endif
}

extern "C" __global__ __aicore__ void bucket_large_k16_b1k(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, PlanK16 p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunLargeK16<1024u, 65536u, 32768u>(seqs, offsets, packed, mask, inverse, caps, p);
#endif
}

extern "C" __global__ __aicore__ void bucket_large_k16_b8k(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, PlanK16 p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    bucket_v4::BpmRunLargeK16<8192u, 49152u, 16384u>(seqs, offsets, packed, mask, inverse, caps, p);
#endif
}
