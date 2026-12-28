/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if defined(__NPU_DEVICE__) && !defined(__DAV_C220_CUBE__)
#define L2_CACHE_HINT 1
#endif
#include <cstdint>
#include "kernel_operator.h"

#ifdef __DAV_C220_VEC__
#include "radial_basis_batch_mc.h"
#include "radial_basis_batch_stream_gen.h"
#include "radial_basis_batch_stream_nb8.h"
#endif

extern "C" __global__ __aicore__ void rb_t1_nb1_al(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTiny1_64_F32_Nb1<true>(d, idx, out, meta, rc, rmin, invH2, es, neg4d);
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_t1_nb1_gn(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTiny1_64_F32_Nb1<false>(d, idx, out, meta, rc, rmin, invH2, es, neg4d);
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_t1_nb2_al(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d, float lim1)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTiny1_64_F32_Nb2<true>(d, idx, out, meta, rc, rmin, invH2, es, neg4d, lim1);
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d; (void)lim1;
#endif
}

extern "C" __global__ __aicore__ void rb_t1_nb2_gn(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d, float lim1)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTiny1_64_F32_Nb2<false>(d, idx, out, meta, rc, rmin, invH2, es, neg4d, lim1);
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d; (void)lim1;
#endif
}

extern "C" __global__ __aicore__ void rb_t1_nb8_al(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTiny1_64_F32_Nb8<true>(d, idx, out, meta, rc, rmin, invH2, es, neg4d);
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_t1_nb8_gn(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTiny1_64_F32_Nb8<false>(d, idx, out, meta, rc, rmin, invH2, es, neg4d);
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_t1_nb16_al(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTiny1_64_F32_Nb16<true>(d, idx, out, meta, rc, rmin, invH2, es, neg4d);
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_t1_nb16_gn(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTiny1_64_F32_Nb16<false>(d, idx, out, meta, rc, rmin, invH2, es, neg4d);
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_mc64_nb8_al(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunMc64F32Nb8<true>(d, idx, out, meta, rc, rmin, invH2, es, neg4d, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_mc64_nb8_gn(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunMc64F32Nb8<false>(d, idx, out, meta, rc, rmin, invH2, es, neg4d, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_mc64_nb16_al(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunMc64F32Nb16<true>(d, idx, out, meta, rc, rmin, invH2, es, neg4d, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_mc64_nb16_gn(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunMc64F32Nb16<false>(d, idx, out, meta, rc, rmin, invH2, es, neg4d, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_mc512_nb16_al(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint64_t p0, uint32_t bu, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunMc512F32Nb16<true>(d, idx, out, p0, bu, rc, rmin, invH2, es, neg4d, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)p0; (void)bu; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_mc512_nb16_gn(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint64_t p0, uint32_t bu, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunMc512F32Nb16<false>(d, idx, out, p0, bu, rc, rmin, invH2, es, neg4d, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)p0; (void)bu; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_mc64_f16_nb16_al(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float ho, float ea, float eb)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunMc64F16Nb16<true>(d, idx, out, meta, rc, rmin, ho, ea, eb, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)ho; (void)ea; (void)eb;
#endif
}

extern "C" __global__ __aicore__ void rb_mc64_f16_nb16_gn(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float ho, float ea, float eb)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunMc64F16Nb16<false>(d, idx, out, meta, rc, rmin, ho, ea, eb, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)ho; (void)ea; (void)eb;
#endif
}

extern "C" __global__ __aicore__ void rb_mc64_f32_gen(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunMc64F32Gen(d, idx, out, meta, rc, rmin, invH2, es, neg4d, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)meta; (void)rc; (void)rmin; (void)invH2; (void)es; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_tiny_f32_gen(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint64_t p0, uint32_t bu, float rc, float rmin, float ho, float ea, float eb)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTinyGen<false>(d, idx, out, p0, bu, rc, rmin, ho, ea, eb, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)p0; (void)bu; (void)rc; (void)rmin; (void)ho; (void)ea; (void)eb;
#endif
}

extern "C" __global__ __aicore__ void rb_tiny_f16_gen(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint64_t p0, uint32_t bu, float rc, float rmin, float ho, float ea, float eb)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunTinyGen<true>(d, idx, out, p0, bu, rc, rmin, ho, ea, eb, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)p0; (void)bu; (void)rc; (void)rmin; (void)ho; (void)ea; (void)eb;
#endif
}

extern "C" __global__ __aicore__ void rb_stream_nb8_al(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint64_t p0, uint32_t bu, float rc, float rmin, float invH2, float negLamInvRc, float lam0, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunStreamF32Nb8<true>(d, idx, out, p0, bu, rc, rmin, invH2, negLamInvRc, lam0, neg4d, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)p0; (void)bu; (void)rc; (void)rmin; (void)invH2; (void)negLamInvRc; (void)lam0; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_stream_nb8_gn(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint64_t p0, uint32_t bu, float rc, float rmin, float invH2, float negLamInvRc, float lam0, float neg4d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunStreamF32Nb8<false>(d, idx, out, p0, bu, rc, rmin, invH2, negLamInvRc, lam0, neg4d, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)p0; (void)bu; (void)rc; (void)rmin; (void)invH2; (void)negLamInvRc; (void)lam0; (void)neg4d;
#endif
}

extern "C" __global__ __aicore__ void rb_stream_f32_vec(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint64_t p0, uint32_t bu, float rc, float rmin, float ho, float ea, float eb)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunStreamGen<false>(d, idx, out, p0, bu, rc, rmin, ho, ea, eb, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)p0; (void)bu; (void)rc; (void)rmin; (void)ho; (void)ea; (void)eb;
#endif
}

extern "C" __global__ __aicore__ void rb_stream_f16_vec(GM_ADDR d, GM_ADDR idx, GM_ADDR out, uint64_t p0, uint32_t bu, float rc, float rmin, float ho, float ea, float eb)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    radial_opt::RunStreamGen<true>(d, idx, out, p0, bu, rc, rmin, ho, ea, eb, static_cast<uint32_t>(get_block_idx()));
#else
    (void)d; (void)idx; (void)out; (void)p0; (void)bu; (void)rc; (void)rmin; (void)ho; (void)ea; (void)eb;
#endif
}
