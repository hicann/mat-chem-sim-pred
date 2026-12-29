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

namespace swg_impl
{

using namespace AscendC;

enum SwgPath : uint32_t
{
    kPathGeneric = 0U,
    kPathLinearTiny = 1U,
    kPathLinearAligned = 2U,
    kPathGatherC1Tiny = 3U,
    kPathGapVcopy = 4U,
    kPathOverlap2Med = 5U,
    kPathOverlap2WideRing = 6U,
    kPathOverlap4Big = 7U,
};

constexpr uint32_t kRowsAlign = 8U;
constexpr uint32_t kWordBytes = 4U;
constexpr uint32_t kOutWords = 8192U;
constexpr uint32_t kInWords = 16384U;

struct KernelTiling
{
    uint32_t length, channels, windows, win;
    uint32_t stride, dilation, tileRows, pathKey;
    uint32_t blockDim, param0, param1, param2;
    uint32_t param3, param4, param5, param6;
};

static __aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

static __aicore__ inline void ComputeWorkRange(uint32_t cid, uint32_t base, uint32_t rem, uint32_t* start,
                                               uint32_t* count)
{
    *start = cid * base + ((cid < rem) ? cid : rem);
    *count = base + ((cid < rem) ? 1U : 0U);
}

static __aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.length = raw->length;
    plan.channels = raw->channels;
    plan.windows = raw->windows;
    plan.win = raw->win;
    plan.stride = raw->stride;
    plan.dilation = raw->dilation;
    plan.tileRows = raw->tileRows;
    plan.pathKey = raw->pathKey;
    plan.blockDim = raw->blockDim;
    plan.param0 = raw->param0;
    plan.param1 = raw->param1;
    plan.param2 = raw->param2;
    plan.param3 = raw->param3;
    plan.param4 = raw->param4;
    plan.param5 = raw->param5;
    plan.param6 = raw->param6;
    return plan;
}

class GatherWindowsGeneric
{
   public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR out, GM_ADDR index, const KernelTiling& cfg)
    {
        cfg_ = cfg;
        const uint64_t total = static_cast<uint64_t>(cfg.windows) * cfg.win;
        const uint64_t tiles = (cfg.tileRows > 0U) ? ((total + cfg.tileRows - 1ULL) / cfg.tileRows) : 0ULL;
        const uint32_t blockNum = GetBlockNum();
        if (blockNum == 0U || tiles == 0ULL)
        {
            return;
        }
        const uint64_t firstTile = tiles * GetBlockIdx() / blockNum;
        const uint64_t endTile = tiles * (GetBlockIdx() + 1U) / blockNum;

        x_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x), static_cast<uint64_t>(cfg.length) * cfg.channels);
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(out), total * cfg.channels);
        index_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(index), total);

        pipe_.InitBuffer(indexQueue_, 1, cfg.tileRows * kWordBytes);
        if (cfg.channels != 0U)
        {
            pipe_.InitBuffer(inputBuffer_, kInWords * kWordBytes);
            pipe_.InitBuffer(offsetsBuffer_, kOutWords * kWordBytes);
            pipe_.InitBuffer(outputQueue_, 1, kOutWords * kWordBytes);
        }
        for (uint64_t tile = firstTile; tile < endTile; ++tile)
        {
            const uint64_t position = tile * cfg.tileRows;
            const uint32_t rows =
                static_cast<uint32_t>(((total - position) < cfg.tileRows) ? (total - position) : cfg.tileRows);
            ProcessTile(position, rows);
        }
    }

   private:
    template <HardEvent ev>
    __aicore__ inline void Sync()
    {
        const TEventID id = pipe_.FetchEventID(ev);
        SetFlag<ev>(id);
        WaitFlag<ev>(id);
    }

    __aicore__ inline uint32_t SourceRow(uint64_t pos) const
    {
        return static_cast<uint32_t>(pos / cfg_.win) * cfg_.stride +
               static_cast<uint32_t>(pos % cfg_.win) * cfg_.dilation;
    }

    __aicore__ inline bool BuildIndices(const LocalTensor<int32_t>& values, uint64_t pos, uint32_t rows,
                                        bool contiguous)
    {
        if (contiguous || cfg_.win == 1U)
        {
            if (contiguous || cfg_.stride == 1U)
            {
                CreateVecIndex(values, static_cast<int32_t>(SourceRow(pos)), rows);
            }
            else
            {
                CreateVecIndex(values, int32_t{0}, rows);
                PipeBarrier<PIPE_V>();
                Muls(values, values, static_cast<int32_t>(cfg_.stride), rows);
                PipeBarrier<PIPE_V>();
                Adds(values, values, static_cast<int32_t>(SourceRow(pos)), rows);
            }
            return false;
        }
        if (cfg_.dilation == 1U && (cfg_.win % kRowsAlign) == 0U)
        {
            uint32_t r = 0U;
            while (r < rows)
            {
                const uint64_t outRow = pos + r;
                const uint32_t toBnd = cfg_.win - static_cast<uint32_t>(outRow % cfg_.win);
                const uint32_t cnt = ((rows - r) < toBnd) ? (rows - r) : toBnd;
                CreateVecIndex(values[r], static_cast<int32_t>(SourceRow(outRow)), cnt);
                r += cnt;
            }
            return false;
        }
        Sync<HardEvent::MTE3_S>();
        for (uint32_t r = 0U; r < rows; ++r)
        {
            values.SetValue(r, static_cast<int32_t>(SourceRow(pos + r)));
        }
        return true;
    }

    __aicore__ inline void CopyContiguousTile(uint64_t pos, uint32_t rows, uint32_t firstSrc)
    {
        const auto inp = inputBuffer_.Get<uint32_t>();
        const uint32_t cnt = rows * cfg_.channels;
        const DataCopyExtParams cp{1, cnt * kWordBytes, 0, 0, 0};
        DataCopyPad(inp, x_[static_cast<uint64_t>(firstSrc) * cfg_.channels], cp,
                    DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_MTE3>();
        DataCopyPad(out_[pos * cfg_.channels], inp, cp);
        Sync<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void GatherTileViaUb(const LocalTensor<int32_t>& indices, uint64_t pos, uint32_t rows,
                                           uint32_t minS, uint64_t srcW, bool scalarIdx)
    {
        const auto inp = inputBuffer_.Get<uint32_t>();
        DataCopyPad(inp, x_[static_cast<uint64_t>(minS) * cfg_.channels],
                    DataCopyExtParams{1, static_cast<uint32_t>(srcW * kWordBytes), 0, 0, 0},
                    DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
        const auto offs = offsetsBuffer_.Get<int32_t>();
        if (cfg_.channels == 1U)
        {
            if (scalarIdx)
            {
                Sync<HardEvent::S_V>();
            }
            else
            {
                PipeBarrier<PIPE_V>();
            }
            Adds(offs, indices, -static_cast<int32_t>(minS), rows);
            PipeBarrier<PIPE_V>();
            Muls(offs, offs, int32_t{4}, rows);
            PipeBarrier<PIPE_V>();
        }
        else
        {
            for (uint32_t r = 0U; r < rows; ++r)
            {
                const uint32_t f = (SourceRow(pos + r) - minS) * cfg_.channels;
                for (uint32_t c = 0U; c < cfg_.channels; ++c)
                {
                    offs.SetValue(r * cfg_.channels + c, static_cast<int32_t>((f + c) * 4U));
                }
            }
            Sync<HardEvent::S_V>();
        }
        auto res = outputQueue_.AllocTensor<uint32_t>();
        Sync<HardEvent::MTE2_V>();
        Gather(res, inp, offs.ReinterpretCast<uint32_t>(), uint32_t{0}, rows * cfg_.channels);
        Sync<HardEvent::V_MTE2>();
        if (cfg_.channels != 1U)
        {
            Sync<HardEvent::V_S>();
        }
        outputQueue_.EnQue(res);
        res = outputQueue_.DeQue<uint32_t>();
        DataCopyPad(out_[pos * cfg_.channels], res, DataCopyExtParams{1, rows * cfg_.channels * kWordBytes, 0, 0, 0});
        outputQueue_.FreeTensor(res);
    }

    __aicore__ inline void GatherTileScalar(uint64_t pos, uint32_t rows)
    {
        auto res = outputQueue_.AllocTensor<uint32_t>();
        Sync<HardEvent::MTE3_S>();
        for (uint32_t r = 0U; r < rows; ++r)
        {
            const uint64_t base = static_cast<uint64_t>(SourceRow(pos + r)) * cfg_.channels;
            for (uint32_t c = 0U; c < cfg_.channels; ++c)
            {
                res.SetValue(r * cfg_.channels + c, x_.GetValue(base + c));
            }
        }
        Sync<HardEvent::S_MTE3>();
        outputQueue_.EnQue(res);
        res = outputQueue_.DeQue<uint32_t>();
        DataCopyPad(out_[pos * cfg_.channels], res, DataCopyExtParams{1, rows * cfg_.channels * kWordBytes, 0, 0, 0});
        outputQueue_.FreeTensor(res);
    }

    __aicore__ inline void GatherValues(const LocalTensor<int32_t>& indices, uint64_t pos, uint32_t rows,
                                        bool contiguous, bool scalarIdx)
    {
        const uint64_t last = pos + rows - 1ULL;
        const uint64_t fw = pos / cfg_.win;
        const uint64_t lw = last / cfg_.win;
        const uint32_t fs = SourceRow(pos);
        const uint32_t ls = SourceRow(last);
        if (contiguous)
        {
            CopyContiguousTile(pos, rows, fs);
            return;
        }
        uint32_t minS = fs;
        uint32_t maxS = ls;
        if (fw != lw)
        {
            const uint32_t ns = static_cast<uint32_t>(fw + 1ULL) * cfg_.stride;
            const uint32_t pe = static_cast<uint32_t>(lw - 1ULL) * cfg_.stride + (cfg_.win - 1U) * cfg_.dilation;
            minS = (ns < minS) ? ns : minS;
            maxS = (pe > maxS) ? pe : maxS;
        }
        const uint64_t srcW = static_cast<uint64_t>(maxS - minS + 1U) * cfg_.channels;
        if (srcW <= kInWords)
        {
            GatherTileViaUb(indices, pos, rows, minS, srcW, scalarIdx);
            return;
        }
        GatherTileScalar(pos, rows);
    }

    __aicore__ inline void ProcessTile(uint64_t pos, uint32_t rows)
    {
        const uint64_t last = pos + rows - 1ULL;
        const uint64_t fw = pos / cfg_.win;
        const uint64_t lw = last / cfg_.win;
        const bool contiguous =
            (cfg_.win == 1U && cfg_.stride == 1U) || (cfg_.dilation == 1U && (cfg_.stride == cfg_.win || fw == lw));
        auto indices = indexQueue_.AllocTensor<int32_t>();
        const bool scalarIdx = BuildIndices(indices, pos, rows, contiguous);

        if (cfg_.channels != 0U)
        {
            GatherValues(indices, pos, rows, contiguous, scalarIdx);
        }
        if (scalarIdx)
        {
            Sync<HardEvent::S_MTE3>();
        }
        indexQueue_.EnQue(indices);
        indices = indexQueue_.DeQue<int32_t>();
        DataCopyPad(index_[pos], indices, DataCopyExtParams{1, rows * kWordBytes, 0, 0, 0});
        indexQueue_.FreeTensor(indices);
    }

    KernelTiling cfg_{};
    TPipe pipe_;
    TBuf<QuePosition::VECIN> inputBuffer_;
    TBuf<QuePosition::VECCALC> offsetsBuffer_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TQue<QuePosition::VECOUT, 1> indexQueue_;
    GlobalTensor<uint32_t> x_;
    GlobalTensor<uint32_t> out_;
    GlobalTensor<int32_t> index_;
};

#if defined(__DAV_C220_VEC__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void StoreWordsUb(__gm__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t words)
{
    if ((words & 7U) == 0U && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL))
    {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(words >> 3U), 0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1, words * 4U, 0, 0, 0, 0);
    }
}

static __aicore__ inline void FillSequentialIndicesUb(__ubuf__ int32_t* ubI, uint32_t startVal, uint32_t count,
                                                      event_t ev)
{
    __ubuf__ uint64_t* ubI64 = reinterpret_cast<__ubuf__ uint64_t*>(ubI);
    const uint32_t seed = (count >= 64U) ? 64U : count;
    const uint32_t pairs = (seed + 1U) >> 1U;
    for (uint32_t k = 0U; k < pairs; ++k)
    {
        const uint32_t v = startVal + (k << 1U);
        ubI64[k] = static_cast<uint64_t>(v) | (static_cast<uint64_t>(v + 1U) << 32U);
    }
    if (count > seed)
    {
        set_flag(PIPE_S, PIPE_V, ev);
        wait_flag(PIPE_S, PIPE_V, ev);
        set_mask_count();
        for (uint32_t f = seed; f < count; f <<= 1U)
        {
            set_vector_mask(0ULL, MinU32(f, count - f));
            vadds(ubI + f, ubI, static_cast<int32_t>(f), 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
    }
    else
    {
        set_flag(PIPE_S, PIPE_MTE3, ev);
        wait_flag(PIPE_S, PIPE_MTE3, ev);
    }
}

static __aicore__ inline void RunLinearTinyPath(GM_ADDR x, GM_ADDR out, GM_ADDR index, const KernelTiling& tiling)
{
    const uint32_t outW = tiling.param0;
    const uint32_t rows = tiling.param1;
    __ubuf__ uint32_t* ubX = reinterpret_cast<__ubuf__ uint32_t*>(0ULL);
    __ubuf__ int32_t* ubI = reinterpret_cast<__ubuf__ int32_t*>(2048ULL);

    copy_gm_to_ubuf(ubX, reinterpret_cast<__gm__ uint32_t*>(x), 0, 1, static_cast<uint16_t>((outW + 7U) >> 3U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    FillSequentialIndicesUb(ubI, 0U, rows, EVENT_ID1);
    StoreWordsUb(reinterpret_cast<__gm__ uint32_t*>(index), reinterpret_cast<__ubuf__ uint32_t*>(ubI), rows);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    StoreWordsUb(reinterpret_cast<__gm__ uint32_t*>(out), ubX, outW);
}

static __aicore__ inline void EmitLinearAlignedIndices(__gm__ int32_t* idxGm, __ubuf__ int32_t* ubI, uint32_t ib0,
                                                       uint32_t ibc, uint32_t maxBlk)
{
    const uint32_t firstIB = MinU32(ibc, maxBlk);
    FillSequentialIndicesUb(ubI, ib0 << 3U, firstIB << 3U, EVENT_ID2);
    copy_ubuf_to_gm(idxGm, ubI, 0, 1, static_cast<uint16_t>(firstIB), 0, 0);
    if (ibc <= maxBlk)
    {
        return;
    }
    set_mask_count();
    for (uint32_t doneB = maxBlk; doneB < ibc; doneB += maxBlk)
    {
        const uint32_t chunkB = MinU32(maxBlk, ibc - doneB);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        set_vector_mask(0ULL, chunkB << 3U);
        vadds(ubI, ubI, static_cast<int32_t>(maxBlk << 3U), 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(idxGm + (static_cast<uint64_t>(doneB) << 3U), ubI, 0, 1, static_cast<uint16_t>(chunkB), 0, 0);
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

static __aicore__ inline void RunLinearAlignedPath(GM_ADDR x, GM_ADDR out, GM_ADDR index, const KernelTiling& tiling)
{
    const uint32_t cid = get_block_idx();
    uint32_t ob0 = 0U;
    uint32_t obc = 0U;
    uint32_t ib0 = 0U;
    uint32_t ibc = 0U;
    ComputeWorkRange(cid, tiling.param0, tiling.param1, &ob0, &obc);
    ComputeWorkRange(cid, tiling.param2, tiling.param3, &ib0, &ibc);

    constexpr uint32_t kMaxBlk = 3072U;
    __ubuf__ uint32_t* ubX = reinterpret_cast<__ubuf__ uint32_t*>(0ULL);
    __ubuf__ int32_t* ubI = reinterpret_cast<__ubuf__ int32_t*>(98304ULL);
    __gm__ uint32_t* xP = reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(ob0) * 8ULL;
    __gm__ uint32_t* oP = reinterpret_cast<__gm__ uint32_t*>(out) + static_cast<uint64_t>(ob0) * 8ULL;
    __gm__ int32_t* idxGm = reinterpret_cast<__gm__ int32_t*>(index) + static_cast<uint64_t>(ib0) * 8ULL;

    const uint32_t firstOB = MinU32(obc, kMaxBlk);
    if (firstOB > 0U)
    {
        copy_gm_to_ubuf(ubX, xP, 0, 1, static_cast<uint16_t>(firstOB), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    }
    if (ibc > 0U)
    {
        EmitLinearAlignedIndices(idxGm, ubI, ib0, ibc, kMaxBlk);
    }
    if (firstOB > 0U)
    {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(oP, ubX, 0, 1, static_cast<uint16_t>(firstOB), 0, 0);
    }
    for (uint32_t doneB = kMaxBlk; doneB < obc; doneB += kMaxBlk)
    {
        const uint32_t chunkB = MinU32(kMaxBlk, obc - doneB);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
        copy_gm_to_ubuf(ubX, xP + static_cast<uint64_t>(doneB) * 8ULL, 0, 1, static_cast<uint16_t>(chunkB), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
        copy_ubuf_to_gm(oP + static_cast<uint64_t>(doneB) * 8ULL, ubX, 0, 1, static_cast<uint16_t>(chunkB), 0, 0);
    }
}

static __aicore__ inline void RunGatherC1TinyPath(GM_ADDR x, GM_ADDR out, GM_ADDR index, const KernelTiling& tiling)
{
    const uint32_t srcB = tiling.param0;
    const uint32_t rows = tiling.param1;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(0ULL), reinterpret_cast<__gm__ uint32_t*>(x), 0, 1,
                    static_cast<uint16_t>(srcB), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    __ubuf__ int32_t* ubI = reinterpret_cast<__ubuf__ int32_t*>(2048ULL);
    __ubuf__ int32_t* ubOff = reinterpret_cast<__ubuf__ int32_t*>(2560ULL);
    __ubuf__ uint32_t* ubOut = reinterpret_cast<__ubuf__ uint32_t*>(4096ULL);

    uint32_t k = 0U;
    for (uint32_t w = 0U; w < tiling.windows; ++w)
    {
        const uint32_t base = w * tiling.stride;
        for (uint32_t l = 0U; l < tiling.win; ++l)
        {
            ubI[k++] = static_cast<int32_t>(base + l * tiling.dilation);
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    StoreWordsUb(reinterpret_cast<__gm__ uint32_t*>(index), reinterpret_cast<__ubuf__ uint32_t*>(ubI), rows);

    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    set_mask_norm();
    set_vector_mask(0ULL, (rows == 64U) ? ~0ULL : ((1ULL << rows) - 1ULL));
    vadd(ubOff, ubI, ubI, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(ubOff, ubOff, ubOff, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(ubOut, reinterpret_cast<__ubuf__ uint32_t*>(ubOff), 0U, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreWordsUb(reinterpret_cast<__gm__ uint32_t*>(out), ubOut, rows);
    set_vector_mask(~0ULL, ~0ULL);
}

static __aicore__ inline void EmitGapIndices(GM_ADDR index, __ubuf__ int32_t* ubI, uint32_t w0, uint32_t wc,
                                             uint32_t win, uint32_t stride)
{
    uint32_t seedW = 1U;
    while (seedW < wc && ((seedW * win) & 7U) != 0U)
    {
        seedW <<= 1U;
    }
    if (seedW > wc)
    {
        seedW = wc;
    }
    uint32_t k = 0U;
    for (uint32_t w = 0U; w < seedW; ++w)
    {
        const uint32_t b = (w0 + w) * stride;
        for (uint32_t l = 0U; l < win; ++l)
        {
            ubI[k++] = static_cast<int32_t>(b + l);
        }
    }
    if (seedW < wc)
    {
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        set_mask_count();
        for (uint32_t f = seedW; f < wc; f <<= 1U)
        {
            set_vector_mask(0ULL, MinU32(f, wc - f) * win);
            vadds(ubI + f * win, ubI, static_cast<int32_t>(f * stride), 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        set_mask_norm();
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    }
    else
    {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    }
    StoreWordsUb(reinterpret_cast<__gm__ uint32_t*>(index) + static_cast<uint64_t>(w0) * win,
                 reinterpret_cast<__ubuf__ uint32_t*>(ubI), wc * win);
}

static __aicore__ inline void RunGapVcopyPath(GM_ADDR x, GM_ADDR out, GM_ADDR index, const KernelTiling& tiling)
{
    uint32_t w0 = 0U;
    uint32_t wc = 0U;
    ComputeWorkRange(get_block_idx(), tiling.param0, tiling.param1, &w0, &wc);
    if (wc == 0U)
    {
        return;
    }
    const uint32_t sliceW = tiling.param2;
    __ubuf__ uint32_t* ubX = reinterpret_cast<__ubuf__ uint32_t*>(0ULL);
    __ubuf__ uint32_t* ubO = reinterpret_cast<__ubuf__ uint32_t*>(65536ULL);
    __ubuf__ int32_t* ubI = reinterpret_cast<__ubuf__ int32_t*>(131072ULL);

    const uint32_t spanB = ((wc - 1U) * sliceW + 8U) >> 3U;
    copy_gm_to_ubuf(ubX, reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(w0) * sliceW, 0, 1,
                    static_cast<uint16_t>(spanB), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    EmitGapIndices(index, ubI, w0, wc, tiling.win, tiling.stride);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    const uint16_t sBlk = static_cast<uint16_t>(sliceW >> 3U);
    const uint16_t sRep = static_cast<uint16_t>(8U * sBlk);
    const uint32_t reps = wc >> 3U;
    const uint32_t tail = wc & 7U;
    if (reps > 0U)
    {
        set_vector_mask(0ULL, ~0ULL);
        vcopy(ubO, ubX, static_cast<uint8_t>(reps), 1, sBlk, 8, sRep);
    }
    if (tail > 0U)
    {
        set_vector_mask(0ULL, (1ULL << (tail * 8U)) - 1ULL);
        vcopy(ubO + reps * 64U, ubX + reps * 8U * sliceW, 1, 1, sBlk, 8, sRep);
    }
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(out) + static_cast<uint64_t>(w0) * 8ULL, ubO, 0, 1,
                    static_cast<uint16_t>(wc), 0, 0);
}

static __aicore__ inline void RunOverlap2MedPath(GM_ADDR x, GM_ADDR out, GM_ADDR index, const KernelTiling& tiling)
{
    uint32_t w0 = 0U;
    uint32_t wc = 0U;
    ComputeWorkRange(get_block_idx(), tiling.param0, tiling.param1, &w0, &wc);
    if (wc == 0U)
    {
        return;
    }
    const uint32_t sliceW = tiling.param2;
    const uint16_t sliceB = static_cast<uint16_t>(sliceW >> 3U);
    const uint16_t winB = static_cast<uint16_t>(2U * sliceB);
    __gm__ uint32_t* xP = reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(w0) * sliceW;
    __gm__ uint32_t* oP = reinterpret_cast<__gm__ uint32_t*>(out) + static_cast<uint64_t>(2U * w0) * sliceW;
    __ubuf__ uint32_t* ubX = reinterpret_cast<__ubuf__ uint32_t*>(0ULL);

    copy_gm_to_ubuf(ubX, xP, 0, 1, static_cast<uint16_t>((wc + 1U) * sliceB), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    const uint32_t spanW = (wc + 1U) * tiling.stride;
    __ubuf__ int32_t* ubI = reinterpret_cast<__ubuf__ int32_t*>(155648ULL);
    FillSequentialIndicesUb(ubI, w0 * tiling.stride, spanW, EVENT_ID1);

    __gm__ int32_t* idxGm = reinterpret_cast<__gm__ int32_t*>(index) + static_cast<uint64_t>(2U * w0) * tiling.stride;
    const uint16_t iWinB = static_cast<uint16_t>((2U * tiling.stride) >> 3U);
    const uint16_t c0 = static_cast<uint16_t>((wc + 1U) >> 1U);
    const uint16_t c1 = static_cast<uint16_t>(wc >> 1U);
    copy_ubuf_to_gm(idxGm, ubI, 0, c0, iWinB, 0, iWinB);
    if (c1 > 0U)
    {
        copy_ubuf_to_gm(idxGm + 2U * tiling.stride, ubI + tiling.stride, 0, c1, iWinB, 0, iWinB);
    }

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(oP, ubX, 0, c0, winB, 0, winB);
    if (c1 > 0U)
    {
        copy_ubuf_to_gm(oP + 2U * sliceW, ubX + sliceW, 0, c1, winB, 0, winB);
    }
}

static __aicore__ inline void EmitWideSliceChunk(__gm__ uint32_t* outGm, __ubuf__ uint32_t* ub, uint32_t sl,
                                                 uint32_t inOff, uint16_t blks, uint32_t sliceSh, uint32_t windows)
{
    if (sl < windows)
    {
        copy_ubuf_to_gm(outGm + (static_cast<uint64_t>(2U * sl) << sliceSh) + inOff, ub, 0, 1, blks, 0, 0);
    }
    if (sl >= 1U)
    {
        copy_ubuf_to_gm(outGm + (static_cast<uint64_t>(2U * sl - 1U) << sliceSh) + inOff, ub, 0, 1, blks, 0, 0);
    }
}

static __aicore__ inline void EmitWideRingIndices(GM_ADDR index, uint32_t cid, const KernelTiling& tiling)
{
    uint32_t is0 = 0U;
    uint32_t isc = 0U;
    ComputeWorkRange(cid, tiling.param2, tiling.param3, &is0, &isc);
    if (isc == 0U)
    {
        return;
    }
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(65536ULL);
    FillSequentialIndicesUb(ip, is0 * tiling.stride, isc * tiling.stride, EVENT_ID7);

    __gm__ int32_t* idxGm = reinterpret_cast<__gm__ int32_t*>(index);
    const uint16_t sB = static_cast<uint16_t>(tiling.stride >> 3U);
    const uint32_t is1 = is0 + isc;
    const uint32_t e0 = MinU32(is1, tiling.windows);
    if (e0 > is0)
    {
        copy_ubuf_to_gm(idxGm + static_cast<uint64_t>(2U * is0) * tiling.stride, ip, 0, static_cast<uint16_t>(e0 - is0),
                        sB, 0, sB);
    }
    const uint32_t f1 = (is0 == 0U) ? 1U : is0;
    if (is1 > f1)
    {
        copy_ubuf_to_gm(idxGm + static_cast<uint64_t>(2U * f1 - 1U) * tiling.stride, ip + (f1 - is0) * tiling.stride, 0,
                        static_cast<uint16_t>(is1 - f1), sB, 0, sB);
    }
}

static __aicore__ inline void PrefetchWideRingSlots(__gm__ uint32_t* xP, uint32_t c0, uint32_t pre)
{
    constexpr uint32_t kChunkW = 2048U;
    constexpr uint32_t kSlotB = kChunkW * 4U;
    constexpr uint16_t kBlks = static_cast<uint16_t>(kChunkW >> 3U);
    for (uint32_t i = 0U; i < pre; ++i)
    {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(i) * kSlotB),
                        xP + static_cast<uint64_t>(c0 + i) * kChunkW, 0, 1, kBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(i));
    }
}

static __aicore__ inline void RunOverlap2WideRingPath(GM_ADDR x, GM_ADDR out, GM_ADDR index, const KernelTiling& tiling)
{
    const uint32_t cid = get_block_idx();
    uint32_t c0 = 0U;
    uint32_t cc = 0U;
    ComputeWorkRange(cid, tiling.param0, tiling.param1, &c0, &cc);
    if (cc == 0U)
    {
        return;
    }
    constexpr uint32_t kChunkW = 2048U;
    constexpr uint32_t kSlotB = kChunkW * 4U;
    constexpr uint16_t kBlks = static_cast<uint16_t>(kChunkW >> 3U);
    constexpr uint32_t kPrefetch = 6U;
    const uint32_t sliceSh = 11U + tiling.param4;
    __gm__ uint32_t* xP = reinterpret_cast<__gm__ uint32_t*>(x);
    __gm__ uint32_t* oP = reinterpret_cast<__gm__ uint32_t*>(out);

    PrefetchWideRingSlots(xP, c0, MinU32(kPrefetch, cc));
    EmitWideRingIndices(index, cid, tiling);

    for (uint32_t i = 0U; i < cc; ++i)
    {
        const uint32_t s = i & 7U;
        const uint32_t gc = c0 + i;
        wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(s));
        EmitWideSliceChunk(oP, reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(s) * kSlotB),
                           gc >> tiling.param4, (gc & tiling.param5) << 11U, kBlks, sliceSh, tiling.windows);
        if (i + 8U < cc)
        {
            set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
        }
        const uint32_t nextP = i + kPrefetch;
        if (nextP < cc)
        {
            const uint32_t ps = nextP & 7U;
            if (nextP >= 8U)
            {
                wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(ps));
            }
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(ps) * kSlotB),
                            xP + static_cast<uint64_t>(c0 + nextP) * kChunkW, 0, 1, kBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(ps));
        }
    }
}

static __aicore__ inline void EmitOverlap4Indices(GM_ADDR index, uint32_t w0, uint32_t wc, uint32_t win,
                                                  uint32_t stride, uint32_t kBatch)
{
    const uint16_t iWinB = static_cast<uint16_t>(win >> 3U);
    __gm__ int32_t* idxGm = reinterpret_cast<__gm__ int32_t*>(index) + static_cast<uint64_t>(w0) * win;
    __ubuf__ int32_t* p = reinterpret_cast<__ubuf__ int32_t*>(86016ULL);

    FillSequentialIndicesUb(p, w0 * stride, win, EVENT_ID1);
    const uint32_t initW = MinU32(wc, kBatch);
    set_mask_count();
    for (uint32_t f = 1U; f < initW; f <<= 1U)
    {
        set_vector_mask(0ULL, MinU32(f, initW - f) * win);
        vadds(p + f * win, p, static_cast<int32_t>(f * stride), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(idxGm, p, 0, 1, static_cast<uint16_t>(initW * iWinB), 0, 0);

    __ubuf__ int32_t* scr = p + kBatch * win;
    uint32_t ti = 0U;
    for (uint32_t f = kBatch; f < wc; f += kBatch, ++ti)
    {
        const uint32_t s = ti & 1U;
        if (ti >= 2U)
        {
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(s + 3U));
        }
        const uint32_t n = MinU32(kBatch, wc - f);
        __ubuf__ int32_t* dst = scr + s * kBatch * win;
        set_vector_mask(0ULL, n * win);
        vadds(dst, p, static_cast<int32_t>(f * stride), 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(s + 3U));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(s + 3U));
        copy_ubuf_to_gm(idxGm + static_cast<uint64_t>(f) * win, dst, 0, 1, static_cast<uint16_t>(n * iWinB), 0, 0);
        if (f + 2U * kBatch < wc)
        {
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(s + 3U));
        }
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

static __aicore__ inline void StoreOverlap4Windows(__gm__ uint32_t* oTile, __ubuf__ uint32_t* xub, uint32_t tw,
                                                   uint32_t sliceW, uint32_t winW, uint16_t winB)
{
    for (uint32_t w = 0U; w < tw; ++w)
    {
        copy_ubuf_to_gm(oTile + static_cast<uint64_t>(w) * winW, xub + w * sliceW, 0, 1, winB, 0, 0);
    }
}

static __aicore__ inline void RunOverlap4BigPath(GM_ADDR x, GM_ADDR out, GM_ADDR index, const KernelTiling& tiling)
{
    uint32_t w0 = 0U;
    uint32_t wc = 0U;
    ComputeWorkRange(get_block_idx(), tiling.param0, tiling.param1, &w0, &wc);
    if (wc == 0U)
    {
        return;
    }
    const uint32_t sliceW = tiling.param2;
    const uint32_t maxTileW = tiling.param3;
    const uint32_t winW = 4U * sliceW;
    const uint32_t sliceB = sliceW >> 3U;
    const uint16_t winB = static_cast<uint16_t>(winW >> 3U);
    __gm__ uint32_t* xP = reinterpret_cast<__gm__ uint32_t*>(x);
    __gm__ uint32_t* oBase = reinterpret_cast<__gm__ uint32_t*>(out) + static_cast<uint64_t>(w0) * winW;
    __ubuf__ uint32_t* xub = reinterpret_cast<__ubuf__ uint32_t*>(0ULL);

    const uint32_t tw0 = MinU32(wc, maxTileW);
    copy_gm_to_ubuf(xub, xP + static_cast<uint64_t>(w0) * sliceW, 0, 1, static_cast<uint16_t>((tw0 + 3U) * sliceB), 0,
                    0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    EmitOverlap4Indices(index, w0, wc, tiling.win, tiling.stride, tiling.param4);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    StoreOverlap4Windows(oBase, xub, tw0, sliceW, winW, winB);

    for (uint32_t tOff = tw0; tOff < wc; tOff += maxTileW)
    {
        const uint32_t tw = MinU32(maxTileW, wc - tOff);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        copy_gm_to_ubuf(xub, xP + static_cast<uint64_t>(w0 + tOff) * sliceW, 0, 1,
                        static_cast<uint16_t>((tw + 3U) * sliceB), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        StoreOverlap4Windows(oBase + static_cast<uint64_t>(tOff) * winW, xub, tw, sliceW, winW, winB);
    }
}

#endif  // __DAV_C220_VEC__ && !ASCENDC_CPU_DEBUG

static __aicore__ inline void ExecuteSlidingWindowGather(GM_ADDR x, GM_ADDR out, GM_ADDR index,
                                                         const KernelTiling& tiling)
{
    if (tiling.windows == 0U || tiling.win == 0U || tiling.channels == 0U)
    {
        return;
    }
#if defined(__DAV_C220_VEC__) && !defined(ASCENDC_CPU_DEBUG)
    switch (tiling.pathKey)
    {
        case kPathLinearTiny:
            RunLinearTinyPath(x, out, index, tiling);
            return;
        case kPathLinearAligned:
            RunLinearAlignedPath(x, out, index, tiling);
            return;
        case kPathGatherC1Tiny:
            RunGatherC1TinyPath(x, out, index, tiling);
            return;
        case kPathGapVcopy:
            RunGapVcopyPath(x, out, index, tiling);
            return;
        case kPathOverlap2Med:
            RunOverlap2MedPath(x, out, index, tiling);
            return;
        case kPathOverlap2WideRing:
            RunOverlap2WideRingPath(x, out, index, tiling);
            return;
        case kPathOverlap4Big:
            RunOverlap4BigPath(x, out, index, tiling);
            return;
        default:
            break;
    }
#endif
    GatherWindowsGeneric op;
    op.Run(x, out, index, tiling);
}

}  // namespace swg_impl

#ifndef SLIDING_WINDOW_GATHER_OPP
extern "C" __global__ __aicore__ void sliding_window_gather_kernel(GM_ADDR x, GM_ADDR out, GM_ADDR index,
                                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const __gm__ swg_impl::KernelTiling* raw = reinterpret_cast<const __gm__ swg_impl::KernelTiling*>(tiling);
    const swg_impl::KernelTiling plan = swg_impl::LoadKernelTiling(raw);
    swg_impl::ExecuteSlidingWindowGather(x, out, index, plan);
}
#endif
