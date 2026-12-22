/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "mace_sc_bwd_prepare_tiling.h"

namespace mace_sc_bwd_prepare_detail
{
using namespace AscendC;
constexpr uint32_t kD = 16;
constexpr uint32_t kK1 = 23;
constexpr uint32_t kK2 = 4;
constexpr uint32_t kC = 96;
constexpr uint32_t kMaxP = 1024;
constexpr uint32_t kMaxP2 = 64;

template <HardEvent EVT>
__aicore__ inline void PrepareSync()
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(EVT));
    SetFlag<EVT>(id);
    WaitFlag<EVT>(id);
}

class MaceScBwdPrepareOp
{
   public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z1, GM_ADDR z2, GM_ADDR tabJ, GM_ADDR tabP, GM_ADDR tabV,
                                GM_ADDR tab2K, GM_ADDR tab2P, GM_ADDR tab2V, GM_ADDR xtm, GM_ADDR z1t, GM_ADDR z2t,
                                GM_ADDR tabJPad, GM_ADDR tabPPad, GM_ADDR tabVPad, GM_ADDR tab2KPad, GM_ADDR tab2PPad,
                                GM_ADDR tab2VPad, GM_ADDR tiling)
    {
        const __gm__ MaceScBwdPrepareKernelTiling* td =
            reinterpret_cast<const __gm__ MaceScBwdPrepareKernelTiling*>(tiling);
        blockNum_ = td->blockNum;
        nTotal_ = td->nTotal;
        mTotal_ = td->mTotal;
        pSize_ = td->pSize;
        pPad_ = td->pPad;
        p2Size_ = td->p2Size;
        p2Pad_ = td->p2Pad;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), nTotal_ * kC * kD);
        z1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z1), nTotal_ * kC * kK1);
        z2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z2), nTotal_ * kC * kK2);
        xtmGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xtm), kD * mTotal_);
        z1tGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z1t), kK1 * mTotal_);
        z2tGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z2t), kK2 * mTotal_);
        tabJGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tabJ), pSize_);
        tabPGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tabP), pSize_);
        tabVGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tabV), pSize_);
        tab2KGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tab2K), p2Size_);
        tab2PGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tab2P), p2Size_);
        tab2VGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tab2V), p2Size_);
        tabJPadGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tabJPad), pPad_);
        tabPPadGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tabPPad), pPad_);
        tabVPadGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tabVPad), pPad_);
        tab2KPadGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tab2KPad), p2Pad_);
        tab2PPadGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tab2PPad), p2Pad_);
        tab2VPadGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tab2VPad), p2Pad_);

        pipe_.InitBuffer(xInBuf_, kC * kD * sizeof(float));
        pipe_.InitBuffer(xOutBuf_, kC * kD * sizeof(float));
        pipe_.InitBuffer(z1Buf_, kC * kK1 * sizeof(float));
        pipe_.InitBuffer(z2Buf_, kC * kK2 * sizeof(float));
        pipe_.InitBuffer(tabJBuf_, kMaxP * sizeof(int32_t));
        pipe_.InitBuffer(tabPBuf_, kMaxP * sizeof(int32_t));
        pipe_.InitBuffer(tabVBuf_, kMaxP * sizeof(float));
        pipe_.InitBuffer(tab2KBuf_, kMaxP2 * sizeof(int32_t));
        pipe_.InitBuffer(tab2PBuf_, kMaxP2 * sizeof(int32_t));
        pipe_.InitBuffer(tab2VBuf_, kMaxP2 * sizeof(float));
        xIn_ = xInBuf_.Get<float>();
        xOut_ = xOutBuf_.Get<float>();
        z1In_ = z1Buf_.Get<float>();
        z2In_ = z2Buf_.Get<float>();
        tabJLocal_ = tabJBuf_.Get<int32_t>();
        tabPLocal_ = tabPBuf_.Get<int32_t>();
        tabVLocal_ = tabVBuf_.Get<float>();
        tab2KLocal_ = tab2KBuf_.Get<int32_t>();
        tab2PLocal_ = tab2PBuf_.Get<int32_t>();
        tab2VLocal_ = tab2VBuf_.Get<float>();
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() == 0)
        {
            CopyTable(tabJGm_, tabJPadGm_, tabJLocal_, pSize_, pPad_);
            CopyTable(tabPGm_, tabPPadGm_, tabPLocal_, pSize_, pPad_);
            CopyTable(tabVGm_, tabVPadGm_, tabVLocal_, pSize_, pPad_);
            CopyTable(tab2KGm_, tab2KPadGm_, tab2KLocal_, p2Size_, p2Pad_);
            CopyTable(tab2PGm_, tab2PPadGm_, tab2PLocal_, p2Size_, p2Pad_);
            CopyTable(tab2VGm_, tab2VPadGm_, tab2VLocal_, p2Size_, p2Pad_);
        }
        for (uint32_t n = static_cast<uint32_t>(GetBlockIdx()); n < nTotal_; n += blockNum_)
        {
            DataCopy(xIn_, xGm_[n * kC * kD], kC * kD);
            DataCopy(z1In_, z1Gm_[n * kC * kK1], kC * kK1);
            DataCopy(z2In_, z2Gm_[n * kC * kK2], kC * kK2);
            PrepareSync<HardEvent::MTE2_V>();
            for (uint32_t d = 0; d < kD; ++d)
            {
                for (uint32_t c = 0; c < kC; ++c)
                {
                    xOut_.SetValue(d * kC + c, xIn_.GetValue(c * kD + d));
                }
            }
            PrepareSync<HardEvent::V_MTE3>();
            for (uint32_t d = 0; d < kD; ++d)
            {
                DataCopy(xtmGm_[d * mTotal_ + n * kC], xOut_[d * kC], kC);
            }
            for (uint32_t k = 0; k < kK1; ++k)
            {
                DataCopy(z1tGm_[k * mTotal_ + n * kC], z1In_[k * kC], kC);
            }
            for (uint32_t k = 0; k < kK2; ++k)
            {
                DataCopy(z2tGm_[k * mTotal_ + n * kC], z2In_[k * kC], kC);
            }
            PrepareSync<HardEvent::MTE3_V>();
            PrepareSync<HardEvent::V_MTE2>();
        }
    }

   private:
    template <typename T>
    __aicore__ inline void CopyTable(GlobalTensor<T>& src, GlobalTensor<T>& dst, LocalTensor<T>& local, uint32_t size,
                                     uint32_t padded)
    {
        Duplicate(local, static_cast<T>(0), padded);
        PrepareSync<HardEvent::V_MTE2>();
        if (size != 0U)
        {
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(
                local, src,
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(size * sizeof(T)), 0U, 0U, 0U), pad);
        }
        PrepareSync<HardEvent::MTE2_V>();
        for (uint32_t i = size; i < padded; ++i) local.SetValue(i, static_cast<T>(0));
        PrepareSync<HardEvent::V_MTE3>();
        DataCopy(dst, local, padded);
        PrepareSync<HardEvent::MTE3_V>();
    }

    TPipe pipe_;
    uint32_t blockNum_ = 1;
    uint32_t nTotal_ = 0;
    uint32_t mTotal_ = 0;
    uint32_t pSize_ = 0;
    uint32_t pPad_ = 0;
    uint32_t p2Size_ = 0;
    uint32_t p2Pad_ = 0;
    GlobalTensor<float> xGm_, z1Gm_, z2Gm_, xtmGm_, z1tGm_, z2tGm_;
    GlobalTensor<int32_t> tabJGm_, tabPGm_, tab2KGm_, tab2PGm_;
    GlobalTensor<float> tabVGm_, tab2VGm_;
    GlobalTensor<int32_t> tabJPadGm_, tabPPadGm_, tab2KPadGm_, tab2PPadGm_;
    GlobalTensor<float> tabVPadGm_, tab2VPadGm_;
    TBuf<TPosition::VECCALC> xInBuf_, xOutBuf_, z1Buf_, z2Buf_;
    TBuf<TPosition::VECCALC> tabJBuf_, tabPBuf_, tabVBuf_, tab2KBuf_, tab2PBuf_, tab2VBuf_;
    LocalTensor<float> xIn_, xOut_, z1In_, z2In_;
    LocalTensor<int32_t> tabJLocal_, tabPLocal_, tab2KLocal_, tab2PLocal_;
    LocalTensor<float> tabVLocal_, tab2VLocal_;
};
}  // namespace mace_sc_bwd_prepare_detail

extern "C" __global__ __aicore__ void mace_sc_bwd_prepare(GM_ADDR x, GM_ADDR z1, GM_ADDR z2, GM_ADDR tabJ, GM_ADDR tabP,
                                                          GM_ADDR tabV, GM_ADDR tab2K, GM_ADDR tab2P, GM_ADDR tab2V,
                                                          GM_ADDR xtm, GM_ADDR z1t, GM_ADDR z2t, GM_ADDR tabJPad,
                                                          GM_ADDR tabPPad, GM_ADDR tabVPad, GM_ADDR tab2KPad,
                                                          GM_ADDR tab2PPad, GM_ADDR tab2VPad, GM_ADDR workspace,
                                                          GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    mace_sc_bwd_prepare_detail::MaceScBwdPrepareOp op;
    op.Init(x, z1, z2, tabJ, tabP, tabV, tab2K, tab2P, tab2V, xtm, z1t, z2t, tabJPad, tabPPad, tabVPad, tab2KPad,
            tab2PPad, tab2VPad, tiling);
    op.Process();
}
