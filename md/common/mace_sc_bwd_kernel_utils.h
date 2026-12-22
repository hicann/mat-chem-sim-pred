/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_SC_BWD_KERNEL_UTILS_H_
#define MACE_SC_BWD_KERNEL_UTILS_H_

#include "kernel_operator.h"
#include "mace_sc_bwd_tiling.h"

namespace mace_sc_bwd_detail
{

using namespace AscendC;

template <HardEvent EVT>
__aicore__ inline void ScbSync()
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(EVT));
    SetFlag<EVT>(id);
    WaitFlag<EVT>(id);
}

__aicore__ inline uint32_t ScbMin(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline void ScbPartition(uint32_t blockNum, uint32_t mTotal, uint32_t& segBeg, uint32_t& segEnd)
{
    if (blockNum == 0U)
    {
        // CWE-369 fix: return an empty range before dividing by an invalid zero core count.
        segBeg = 0U;
        segEnd = 0U;
        return;
    }
    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t m8 = mTotal / MACE_SCB_M8_ALIGN;
    segBeg = MACE_SCB_M8_ALIGN * ((blockIdx * m8 + blockNum - 1U) / blockNum);
    segEnd = MACE_SCB_M8_ALIGN * (((blockIdx + 1U) * m8 + blockNum - 1U) / blockNum);
}

template <typename T>
__aicore__ inline void ScbCopyIn(LocalTensor<T> dst, GlobalTensor<T>& src, uint64_t offset, uint32_t count)
{
    DataCopyPadExtParams<T> padKeep{false, 0, 0, T{}};
    DataCopyPad(dst, src[offset],
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(count * sizeof(T)),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                padKeep);
}

template <typename T>
__aicore__ inline void ScbCopyOut(GlobalTensor<T>& dst, uint64_t offset, LocalTensor<T> src, uint32_t count)
{
    DataCopyPad(dst[offset], src,
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(count * sizeof(T)),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
}

__aicore__ inline void ScbCopyRowsIn(LocalTensor<float>& dst, GlobalTensor<float>& src, uint32_t rows,
                                     uint32_t localStride, uint32_t mTotal, uint32_t col, uint32_t count)
{
    for (uint32_t row = 0; row < rows; ++row)
    {
        ScbCopyIn(dst[row * localStride], src, static_cast<uint64_t>(row) * mTotal + col, count);
    }
}

__aicore__ inline void ScbClearRows(LocalTensor<float>& dst, uint32_t rows, uint32_t localStride, uint32_t count)
{
    for (uint32_t row = 0; row < rows; ++row)
    {
        Duplicate(dst[row * localStride], 0.0F, count);
    }
}

__aicore__ inline void ScbClearRowPair(LocalTensor<float>& first, LocalTensor<float>& second, uint32_t rows,
                                       uint32_t localStride, uint32_t count)
{
    for (uint32_t row = 0; row < rows; ++row)
    {
        Duplicate(first[row * localStride], 0.0F, count);
        Duplicate(second[row * localStride], 0.0F, count);
    }
}

__aicore__ inline void ScbCopyRowPairOut(GlobalTensor<float>& firstGm, GlobalTensor<float>& secondGm,
                                         LocalTensor<float>& first, LocalTensor<float>& second, uint32_t rows,
                                         uint32_t localStride, uint32_t mTotal, uint32_t col, uint32_t count)
{
    for (uint32_t row = 0; row < rows; ++row)
    {
        const uint64_t offset = static_cast<uint64_t>(row) * mTotal + col;
        ScbCopyOut(firstGm, offset, first[row * localStride], count);
        ScbCopyOut(secondGm, offset, second[row * localStride], count);
    }
}

struct ScbCode3
{
    uint32_t i;
    int32_t k;
    uint32_t w;
    uint32_t v;
};

struct ScbCode2
{
    uint32_t k;
    uint32_t w;
    uint32_t v;
};

__aicore__ inline ScbCode3 ScbDecodeCode3(int32_t code)
{
    return {static_cast<uint32_t>(code & 15), (code >> MACE_SCB_CODE_K_SHIFT) & 31,
            static_cast<uint32_t>((code >> MACE_SCB_CODE_W_SHIFT) & 15),
            static_cast<uint32_t>((code >> MACE_SCB_CODE_V_SHIFT) & 15)};
}

__aicore__ inline ScbCode2 ScbDecodeCode2(int32_t code)
{
    return {static_cast<uint32_t>(code & 3), static_cast<uint32_t>((code >> MACE_SCB_CODE2_W_SHIFT) & 15),
            static_cast<uint32_t>((code >> MACE_SCB_CODE2_V_SHIFT) & 15)};
}

class ScbSparseTables
{
   public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR tabJ, GM_ADDR tabP, GM_ADDR tabV, GM_ADDR tab2K, GM_ADDR tab2P,
                                GM_ADDR tab2V, uint32_t p, uint32_t p2)
    {
        p_ = p;
        p2_ = p2;
        tabJGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tabJ), p_);
        tabPGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tabP), p_);
        tabVGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tabV), p_);
        tab2KGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tab2K), p2_);
        tab2PGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tab2P), p2_);
        tab2VGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tab2V), p2_);
        InitBuffers(pipe);
        GetLocalTensors();
    }

    __aicore__ inline void Load()
    {
        if (p_ > 0)
        {
            ScbCopyIn(tabJL_, tabJGm_, 0, p_);
            ScbCopyIn(tabPL_, tabPGm_, 0, p_);
            ScbCopyIn(tabVL_, tabVGm_, 0, p_);
        }
        if (p2_ > 0)
        {
            ScbCopyIn(tab2KL_, tab2KGm_, 0, p2_);
            ScbCopyIn(tab2PL_, tab2PGm_, 0, p2_);
            ScbCopyIn(tab2VL_, tab2VGm_, 0, p2_);
        }
    }

    __aicore__ inline void Decode()
    {
        ScbSync<HardEvent::MTE2_S>();
        for (uint32_t e = 0; e < p_; ++e)
        {
            const int32_t j = tabJL_.GetValue(e);
            const int32_t pp = tabPL_.GetValue(e);
            const int32_t i = j / static_cast<int32_t>(MACE_SCB_K1);
            const int32_t k = j % static_cast<int32_t>(MACE_SCB_K1);
            const int32_t w = pp / static_cast<int32_t>(MACE_SCB_D);
            const int32_t v = pp % static_cast<int32_t>(MACE_SCB_D);
            codeA_.SetValue(
                e, i | (k << MACE_SCB_CODE_K_SHIFT) | (w << MACE_SCB_CODE_W_SHIFT) | (v << MACE_SCB_CODE_V_SHIFT));
        }
        for (uint32_t e = 0; e < p2_; ++e)
        {
            const int32_t k2 = tab2KL_.GetValue(e);
            const int32_t pp = tab2PL_.GetValue(e);
            const int32_t w = pp / static_cast<int32_t>(MACE_SCB_D);
            const int32_t v = pp % static_cast<int32_t>(MACE_SCB_D);
            code2A_.SetValue(e, k2 | (w << MACE_SCB_CODE2_W_SHIFT) | (v << MACE_SCB_CODE2_V_SHIFT));
        }
    }

    __aicore__ inline int32_t Code3(uint32_t e) { return codeA_.GetValue(e); }

    __aicore__ inline float Value3(uint32_t e) { return tabVL_.GetValue(e); }

    __aicore__ inline int32_t Code2(uint32_t e) { return code2A_.GetValue(e); }

    __aicore__ inline float Value2(uint32_t e) { return tab2VL_.GetValue(e); }

   private:
    __aicore__ inline void InitBuffers(TPipe& pipe)
    {
        pipe.InitBuffer(bufTabJ_, MACE_SCB_P_MAX * sizeof(int32_t));
        pipe.InitBuffer(bufTabP_, MACE_SCB_P_MAX * sizeof(int32_t));
        pipe.InitBuffer(bufTabV_, MACE_SCB_P_MAX * sizeof(float));
        pipe.InitBuffer(bufCodeA_, MACE_SCB_P_MAX * sizeof(int32_t));
        pipe.InitBuffer(bufTab2K_, MACE_SCB_P2_MAX * sizeof(int32_t));
        pipe.InitBuffer(bufTab2P_, MACE_SCB_P2_MAX * sizeof(int32_t));
        pipe.InitBuffer(bufTab2V_, MACE_SCB_P2_MAX * sizeof(float));
        pipe.InitBuffer(bufCode2A_, MACE_SCB_P2_MAX * sizeof(int32_t));
    }

    __aicore__ inline void GetLocalTensors()
    {
        codeA_ = bufCodeA_.Get<int32_t>();
        code2A_ = bufCode2A_.Get<int32_t>();
        tabJL_ = bufTabJ_.Get<int32_t>();
        tabPL_ = bufTabP_.Get<int32_t>();
        tabVL_ = bufTabV_.Get<float>();
        tab2KL_ = bufTab2K_.Get<int32_t>();
        tab2PL_ = bufTab2P_.Get<int32_t>();
        tab2VL_ = bufTab2V_.Get<float>();
    }

    uint32_t p_ = 0;
    uint32_t p2_ = 0;
    GlobalTensor<int32_t> tabJGm_, tabPGm_, tab2KGm_, tab2PGm_;
    GlobalTensor<float> tabVGm_, tab2VGm_;
    TBuf<TPosition::VECCALC> bufTabJ_, bufTabP_, bufTabV_, bufCodeA_;
    TBuf<TPosition::VECCALC> bufTab2K_, bufTab2P_, bufTab2V_, bufCode2A_;
    LocalTensor<int32_t> codeA_, code2A_, tabJL_, tabPL_, tab2KL_, tab2PL_;
    LocalTensor<float> tabVL_, tab2VL_;
};

}  // namespace mace_sc_bwd_detail

#endif  // MACE_SC_BWD_KERNEL_UTILS_H_
