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
#include <limits>
#include "tiling/platform/platform_ascendc.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SlidingWindowGatherTilingData)
TILING_DATA_FIELD_DEF(int32_t, routeId);
TILING_DATA_FIELD_DEF(int64_t, numWin);
TILING_DATA_FIELD_DEF(int64_t, dimC);
TILING_DATA_FIELD_DEF(int64_t, winSize);
TILING_DATA_FIELD_DEF(int64_t, stride);
TILING_DATA_FIELD_DEF(int64_t, dilation);
TILING_DATA_FIELD_DEF(int64_t, segE);
TILING_DATA_FIELD_DEF(int64_t, activeAiv);
TILING_DATA_FIELD_DEF(uint64_t, qr);
TILING_DATA_FIELD_DEF(uint64_t, sc);
TILING_DATA_FIELD_DEF(uint64_t, ic);
TILING_DATA_FIELD_DEF(uint64_t, rcp);
TILING_DATA_FIELD_DEF(int32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SlidingWindowGather, SlidingWindowGatherTilingData)

}

namespace qiji_sw_opp {

enum SwOppRoute : int32_t {
    SW_OPP_NOOP = 0,
    SW_OPP_MIX_CPY = 1,
    SW_OPP_MIX_G2D_W4 = 2,
    SW_OPP_MIX_G1D = 3,
    SW_OPP_MIX_SP8 = 4,
    SW_OPP_CONTIG_2STG = 5,
    SW_OPP_HOV32K_3S = 6,
    SW_OPP_MED64_4C = 7,
    SW_OPP_OV4X_DBUF8 = 8,
    SW_OPP_FB_F32 = 9,
    SW_OPP_FB_F16 = 10
};

struct SwOppShapeMeta {
    int64_t dimN;
    int64_t dimC;
    int64_t win;
    int64_t stride;
    int64_t dilation;
    int64_t numWin;
    int64_t totRows;
    int64_t yBytes;
    int64_t iBytes;
    bool isFp16;
};

static bool SwOppMulOk(int64_t lhs, int64_t rhs, int64_t* prod)
{
    return !__builtin_mul_overflow(lhs, rhs, prod);
}

static bool SwOppCalcWindows(
    int64_t dimN, int64_t win, int64_t stride, int64_t dilation, int64_t* outNumWin)
{
    if (dimN < 0 || win <= 0 || stride <= 0 || dilation <= 0) {
        return false;
    }
    int64_t spanBase = 0;
    if (!SwOppMulOk(win - 1, dilation, &spanBase)) {
        return false;
    }
    if (spanBase > std::numeric_limits<int64_t>::max() - 1) {
        return false;
    }
    const int64_t span = spanBase + 1;
    if (dimN < span) {
        *outNumWin = 0;
        return true;
    }
    if (stride == 0) {
        return false;
    }
    *outNumWin = (dimN - span) / stride + 1;
    return true;
}

static bool SwOppReadAttrs(
    const gert::RuntimeAttrs* attrs, int64_t* win, int64_t* stride, int64_t* dilation)
{
    if (attrs == nullptr) {
        return false;
    }
    const int64_t* pWin = attrs->GetInt(0);
    const int64_t* pStride = attrs->GetInt(1);
    const int64_t* pDilation = attrs->GetInt(2);
    if (pWin == nullptr || pStride == nullptr || pDilation == nullptr) {
        return false;
    }
    *win = *pWin;
    *stride = *pStride;
    *dilation = *pDilation;
    return (*win > 0 && *stride > 0 && *dilation > 0);
}

ge::graphStatus SwInferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* outShape = context->GetOutputShape(0);
    gert::Shape* idxShape = context->GetOutputShape(1);
    if (xShape == nullptr || outShape == nullptr || idxShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    int64_t win = 0;
    int64_t stride = 0;
    int64_t dilation = 0;
    if (!SwOppReadAttrs(context->GetAttrs(), &win, &stride, &dilation)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t dimN = xShape->GetDim(0);
    const int64_t dimC = xShape->GetDim(1);
    int64_t numWin = 0;
    if (dimC <= 0 || !SwOppCalcWindows(dimN, win, stride, dilation, &numWin)) {
        return ge::GRAPH_FAILED;
    }
    outShape->SetDimNum(3);
    outShape->SetDim(0, numWin);
    outShape->SetDim(1, win);
    outShape->SetDim(2, dimC);
    idxShape->SetDimNum(2);
    idxShape->SetDim(0, numWin);
    idxShape->SetDim(1, win);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDt = context->GetInputDataType(0);
    if (xDt != ge::DT_FLOAT && xDt != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, xDt);
    context->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

static void SwOppSeedTiling(
    const SwOppShapeMeta& m, optiling::SlidingWindowGatherTilingData& td)
{
    td.set_routeId(SW_OPP_NOOP);
    td.set_numWin(m.numWin);
    td.set_dimC(m.dimC);
    td.set_winSize(m.win);
    td.set_stride(m.stride);
    td.set_dilation(m.dilation);
    td.set_segE(0);
    td.set_activeAiv(0);
    td.set_qr(0ULL);
    td.set_sc(0ULL);
    td.set_ic(0ULL);
    td.set_rcp(0ULL);
    td.set_blockDim(1);
}

static bool SwOppPickCpy(
    const SwOppShapeMeta& m, optiling::SlidingWindowGatherTilingData& td)
{
    if (m.dilation >= 2 || m.stride != m.win || m.yBytes > 2048 || m.iBytes > 2048) {
        return false;
    }
    const uint64_t ym = ((m.yBytes & 31LL) == 0) ? (1ULL << 48) : 0ULL;
    const uint64_t im = ((m.iBytes & 31LL) == 0) ? (1ULL << 49) : 0ULL;
    const uint64_t np = static_cast<uint64_t>((m.totRows + 1) >> 1);
    td.set_routeId(SW_OPP_MIX_CPY);
    td.set_activeAiv(2);
    td.set_blockDim(1);
    td.set_sc(static_cast<uint64_t>(m.yBytes)
        | (static_cast<uint64_t>(m.iBytes) << 16) | (np << 32) | ym | im);
    return true;
}

static bool SwOppPickG2d(
    const SwOppShapeMeta& m, optiling::SlidingWindowGatherTilingData& td)
{
    if (m.dimC != 2 || m.win != 4 || m.dilation >= 2) {
        return false;
    }
    if (m.numWin < 2 || m.numWin > 16) {
        return false;
    }
    int64_t span15 = 0;
    if (!SwOppMulOk(15, m.stride, &span15) || span15 > 2044) {
        return false;
    }
    const int64_t inB = ((m.numWin - 1) * m.stride + 4) * 8;
    if (((inB + 31) & ~31LL) > 16384 || (span15 + 4) * 8 > 16384) {
        return false;
    }
    td.set_routeId(SW_OPP_MIX_G2D_W4);
    td.set_activeAiv(2);
    td.set_blockDim(1);
    td.set_sc(static_cast<uint64_t>((inB + 31) >> 5)
        | (static_cast<uint64_t>(m.numWin) << 16)
        | (static_cast<uint64_t>(m.iBytes) << 32)
        | (static_cast<uint64_t>(m.stride) << 48));
    return true;
}

static bool SwOppPickG1d(
    const SwOppShapeMeta& m, optiling::SlidingWindowGatherTilingData& td)
{
    if (m.dimC >= 2 || m.totRows > 64) {
        return false;
    }
    int64_t sSpan = 0;
    int64_t dSpan = 0;
    if (!SwOppMulOk(m.numWin - 1, m.stride, &sSpan) || !SwOppMulOk(m.win - 1, m.dilation, &dSpan)) {
        return false;
    }
    if (sSpan > 8192 || dSpan > 8192) {
        return false;
    }
    const int64_t inB = (sSpan + dSpan + 1) * 4;
    if (((inB + 31) & ~31LL) > 32768) {
        return false;
    }
    td.set_routeId(SW_OPP_MIX_G1D);
    td.set_activeAiv(2);
    td.set_blockDim(1);
    td.set_sc(static_cast<uint64_t>((inB + 31) >> 5)
        | (static_cast<uint64_t>(m.iBytes) << 16)
        | (static_cast<uint64_t>(m.numWin) << 32)
        | (static_cast<uint64_t>(m.win) << 48));
    td.set_ic(static_cast<uint64_t>(static_cast<uint32_t>(m.stride))
        | (static_cast<uint64_t>(static_cast<uint32_t>(m.dilation)) << 32));
    return true;
}

static bool SwOppPickSp8(
    const SwOppShapeMeta& m, optiling::SlidingWindowGatherTilingData& td)
{
    if (m.dilation >= 2 || m.dimC >= 2 || m.win != 8 || m.stride <= 8) {
        return false;
    }
    if ((m.stride & 7LL) != 0 || m.stride > 0xFFFFFFLL || m.numWin < 2 || m.numWin > 64) {
        return false;
    }
    const int64_t bstep = m.stride >> 3;
    int64_t sp = 0;
    if (!SwOppMulOk(m.numWin - 1, bstep, &sp)) {
        return false;
    }
    const int64_t inBk = sp + 1;
    if (inBk > 512 || (bstep << 3) > 255) {
        return false;
    }
    td.set_routeId(SW_OPP_MIX_SP8);
    td.set_activeAiv(2);
    td.set_blockDim(1);
    td.set_sc(static_cast<uint64_t>(m.numWin)
        | (static_cast<uint64_t>(inBk) << 16)
        | (static_cast<uint64_t>(bstep) << 32)
        | (static_cast<uint64_t>(m.stride) << 40));
    return true;
}

static bool SwOppPickContig(
    const SwOppShapeMeta& m, int64_t dieAiv, optiling::SlidingWindowGatherTilingData& td)
{
    if (m.stride != m.win || m.dimC >= 2 || m.totRows < 8192 || (m.totRows & 127LL) != 0) {
        return false;
    }
    const int64_t u128 = m.totRows >> 7;
    const int64_t actAiv = (u128 < dieAiv) ? u128 : dieAiv;
    if (actAiv <= 0) {
        return false;
    }
    const int64_t qu = u128 / actAiv;
    const int64_t ru = u128 % actAiv;
    if (qu > 0xFFFFFFFFLL || ru > 0xFFFFFFFFLL) {
        return false;
    }
    td.set_routeId(SW_OPP_CONTIG_2STG);
    td.set_activeAiv(actAiv);
    td.set_blockDim(static_cast<int32_t>((actAiv + 1) >> 1));
    td.set_qr(static_cast<uint64_t>(qu) | (static_cast<uint64_t>(ru) << 32));
    return true;
}

static bool SwOppPickHov32k(
    const SwOppShapeMeta& m, int64_t segB, int64_t dieAic,
    optiling::SlidingWindowGatherTilingData& td)
{
    if (m.yBytes < 1048576 || (m.win & 63LL) != 0 || m.win > 4096 || segB != 32768) {
        return false;
    }
    const int64_t nSeg = m.numWin + 1;
    const int64_t actAic = (((nSeg + 1) >> 1) < dieAic) ? ((nSeg + 1) >> 1) : dieAic;
    const int64_t actAiv = actAic << 1;
    if (m.numWin < 2 || actAic < 1 || actAiv > 256 || actAiv <= 0) {
        return false;
    }
    const int64_t qSeg = nSeg / actAiv;
    const int64_t rSeg = nSeg % actAiv;
    const int64_t nLit = (rSeg == 0) ? actAiv : (actAiv - rSeg);
    if (nLit <= 0 || qSeg > 0xFFFFFFFFLL) {
        return false;
    }
    const int64_t iq = m.numWin / nLit;
    const int64_t ir = m.numWin % nLit;
    if (iq > 0xFFFFFFFFLL || ir > 0xFFFFFFFFLL) {
        return false;
    }
    const uint64_t uAiv = static_cast<uint64_t>(actAiv);
    td.set_routeId(SW_OPP_HOV32K_3S);
    td.set_activeAiv(actAiv);
    td.set_blockDim(static_cast<int32_t>(actAic));
    td.set_sc(static_cast<uint64_t>(qSeg)
        | (static_cast<uint64_t>(nLit) << 32) | (static_cast<uint64_t>(m.win) << 48));
    td.set_ic(static_cast<uint64_t>(iq) | (static_cast<uint64_t>(ir) << 32));
    td.set_rcp((rSeg == 0) ? 0ULL : ((0x100000000ULL + uAiv - 1ULL) / uAiv));
    return true;
}

static bool SwOppPickMed64(
    const SwOppShapeMeta& m, int64_t segE, int64_t segB, int64_t dieAic,
    optiling::SlidingWindowGatherTilingData& td)
{
    if (m.yBytes > 524288 || m.win != 64 || m.numWin < 2 || m.numWin > 2048) {
        return false;
    }
    int64_t actAiv = m.yBytes / 24576;
    actAiv = (actAiv < 1) ? 1 : actAiv;
    actAiv = (actAiv > dieAic) ? dieAic : actAiv;
    actAiv = (actAiv > m.numWin) ? m.numWin : actAiv;
    if (actAiv <= 0) {
        return false;
    }
    const int64_t perC = (m.numWin + actAiv - 1) / actAiv;
    int64_t ubNeed = 0;
    const int64_t wBlk = (segE << 1) >> 3;
    if (!SwOppMulOk(perC + 1, segB, &ubNeed)) {
        return false;
    }
    if (wBlk > 65535 || ubNeed > 98304 || perC * 256 > 65536) {
        return false;
    }
    td.set_routeId(SW_OPP_MED64_4C);
    td.set_segE(segE);
    td.set_activeAiv(actAiv);
    td.set_blockDim(static_cast<int32_t>((actAiv + 1) >> 1));
    return true;
}

static bool SwOppPickOv4x(
    const SwOppShapeMeta& m, int64_t dieAic, optiling::SlidingWindowGatherTilingData& td)
{
    if (m.dimC >= 2 || m.stride != 256 || m.win != 1024 || m.yBytes < 262144) {
        return false;
    }
    if (m.numWin < 2 || m.numWin > 4194304) {
        return false;
    }
    const int64_t needC = (m.numWin + 1) >> 1;
    const int64_t actAic = (needC < dieAic) ? needC : dieAic;
    if (actAic < 1 || actAic > 128) {
        return false;
    }
    td.set_routeId(SW_OPP_OV4X_DBUF8);
    td.set_activeAiv(actAic << 1);
    td.set_blockDim(static_cast<int32_t>(actAic));
    return true;
}

static bool SwOppPickMultiCore(
    const SwOppShapeMeta& m, int64_t dieAiv, int64_t dieAic,
    optiling::SlidingWindowGatherTilingData& td)
{
    if (m.dilation >= 2 || dieAiv < 2 || dieAic < 1) {
        return false;
    }
    if (SwOppPickContig(m, dieAiv, td)) {
        return true;
    }
    int64_t twoSt = 0;
    int64_t segE = 0;
    int64_t segB = 0;
    const bool halfOv = SwOppMulOk(2, m.stride, &twoSt) && (m.win == twoSt) && ((m.win & 7LL) == 0);
    if (halfOv && SwOppMulOk(m.stride, m.dimC, &segE) && SwOppMulOk(segE, 4, &segB)) {
        if ((segB & 31LL) == 0) {
            if (SwOppPickHov32k(m, segB, dieAic, td) || SwOppPickMed64(m, segE, segB, dieAic, td)) {
                return true;
            }
        }
    }
    return SwOppPickOv4x(m, dieAic, td);
}

static bool SwOppFillMetaBytes(
    int64_t dimN, int64_t dimC, int64_t win, int64_t numWin, bool isFp16, SwOppShapeMeta* meta)
{
    int64_t xEl = 0;
    int64_t totRows = 0;
    int64_t outEl = 0;
    int64_t yBytes = 0;
    int64_t iBytes = 0;
    const int64_t elemB = isFp16 ? 2 : 4;
    if (!SwOppMulOk(dimN, dimC, &xEl) || !SwOppMulOk(numWin, win, &totRows)) {
        return false;
    }
    if (!SwOppMulOk(totRows, dimC, &outEl) || !SwOppMulOk(outEl, elemB, &yBytes)) {
        return false;
    }
    if (!SwOppMulOk(totRows, 4, &iBytes)) {
        return false;
    }
    meta->totRows = totRows;
    meta->yBytes = yBytes;
    meta->iBytes = iBytes;
    return true;
}

static bool SwOppParseContext(gert::TilingContext* context, SwOppShapeMeta* meta)
{
    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(0);
    if (xShape == nullptr || xDesc == nullptr) {
        return false;
    }
    const gert::Shape& s = xShape->GetStorageShape();
    const ge::DataType dt = xDesc->GetDataType();
    if (s.GetDimNum() != 2 || (dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16)) {
        return false;
    }
    int64_t win = 0;
    int64_t stride = 0;
    int64_t dilation = 0;
    if (!SwOppReadAttrs(context->GetAttrs(), &win, &stride, &dilation)) {
        return false;
    }
    const int64_t dimN = s.GetDim(0);
    const int64_t dimC = s.GetDim(1);
    int64_t numWin = 0;
    if (dimC <= 0 || !SwOppCalcWindows(dimN, win, stride, dilation, &numWin)) {
        return false;
    }
    meta->dimN = dimN;
    meta->dimC = dimC;
    meta->win = win;
    meta->stride = stride;
    meta->dilation = dilation;
    meta->numWin = numWin;
    meta->isFp16 = (dt == ge::DT_FLOAT16);
    return SwOppFillMetaBytes(dimN, dimC, win, numWin, meta->isFp16, meta);
}

static void SwOppSelectRoute(
    const SwOppShapeMeta& m, int64_t aivNum, optiling::SlidingWindowGatherTilingData& td)
{
    SwOppSeedTiling(m, td);
    if (m.numWin == 0) {
        return;
    }
    if (!m.isFp16) {
        if (SwOppPickCpy(m, td) || SwOppPickG2d(m, td) || SwOppPickG1d(m, td) || SwOppPickSp8(m, td)) {
            return;
        }
    }
    const int64_t dieAiv = (aivNum >= 4) ? (aivNum >> 1) : ((aivNum >= 2) ? aivNum : 1);
    const int64_t dieAic = (dieAiv >= 2) ? (dieAiv >> 1) : 1;
    if (!m.isFp16 && SwOppPickMultiCore(m, dieAiv, dieAic, td)) {
        return;
    }
    int64_t grid = dieAiv;
    const int64_t need = (m.totRows + 63) / 64;
    grid = (need < grid) ? need : grid;
    grid = (grid < 1) ? 1 : grid;
    td.set_routeId(m.isFp16 ? SW_OPP_FB_F16 : SW_OPP_FB_F32);
    td.set_activeAiv(grid);
    td.set_blockDim(static_cast<int32_t>((grid + 1) >> 1));
}

ge::graphStatus SwTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    SwOppShapeMeta meta{};
    if (!SwOppParseContext(context, &meta)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC plat(context->GetPlatformInfo());
    int64_t aivNum = static_cast<int64_t>(plat.GetCoreNumAiv());
    if (aivNum <= 0) {
        aivNum = 40;
    }
    optiling::SlidingWindowGatherTilingData td;
    SwOppSelectRoute(meta, aivNum, td);

    const int32_t blk = (td.get_blockDim() > 0) ? td.get_blockDim() : 1;
    context->SetBlockDim(static_cast<uint32_t>(blk));
    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        ws[0] = static_cast<size_t>(plat.GetLibApiWorkSpaceSize());
    }
    gert::TilingData* raw = context->GetRawTilingData();
    if (raw == nullptr) {
        return ge::GRAPH_FAILED;
    }
    td.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(td.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}

#define QIJI_SW_OPP_MODE
#include "sliding_window_gather_def.h"
