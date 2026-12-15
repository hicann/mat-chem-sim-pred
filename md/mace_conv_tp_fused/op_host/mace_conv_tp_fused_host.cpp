/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mace_conv_tp_fused_host.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

#include "../mace_conv_tp_fused_tiling.h"
#include "acl/acl.h"

namespace
{
// Element counts of the buffers of one call.
struct Geometry
{
    int64_t numEdges;
    int64_t dimIn1;
    int64_t dimOut;
    int64_t nPaths;
    int64_t ytLen;
    int64_t nIdx;
};

uint64_t WorkspaceSize() { return (sizeof(MaceConvTpTiling) + 31U) / 32U * 32U; }

bool InRange(int64_t value, uint32_t low, uint32_t high)
{
    return value >= static_cast<int64_t>(low) && value <= static_cast<int64_t>(high);
}

// The plan bounds every size below; the plan itself lives on the device, so the kernels re-check
// the six sizes against the plan header before computing anything.
bool ValidGeometry(const Geometry& g)
{
    return InRange(g.numEdges, 1U, static_cast<uint32_t>(INT32_MAX)) && InRange(g.dimIn1, MCT_MUL, MCT_MAX_DIM_IN1) &&
           InRange(g.dimOut, MCT_MUL, MCT_MAX_DIM_OUT) && InRange(g.nPaths, 1U, MCT_MAX_PATHS) &&
           InRange(g.ytLen, 1U, MCT_MAX_YT_LEN) && InRange(g.nIdx, 8U, MCT_MAX_N_IDX) && g.nIdx % 8 == 0;
}

bool ValidPointers(void* const* pointers, uint32_t count, void* workspace)
{
    for (uint32_t left = 0U; left < count; ++left)
    {
        if (pointers[left] == nullptr || pointers[left] == workspace)
        {
            return false;
        }
        for (uint32_t right = left + 1U; right < count; ++right)
        {
            if (pointers[left] == pointers[right])
            {
                return false;
            }
        }
    }
    return true;
}

bool ValidRequest(void* const* pointers, uint32_t count, const Geometry& g, void* workspace, uint64_t workspaceSize,
                  void* stream)
{
    return stream != nullptr && workspace != nullptr && ValidGeometry(g) && workspaceSize >= WorkspaceSize() &&
           ValidPointers(pointers, count, workspace);
}

uint32_t VectorCoreNum()
{
    int32_t deviceId = 0;
    if (aclrtGetDevice(&deviceId) != ACL_SUCCESS)
    {
        return 1U;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS || cores <= 0)
    {
        return 1U;
    }
    return static_cast<uint32_t>(std::min<int64_t>(cores, 65535));
}

MaceConvTpTiling MakeTiling(const Geometry& g)
{
    MaceConvTpTiling tiling{};
    const uint32_t edges = static_cast<uint32_t>(g.numEdges);
    const uint32_t blockNum = std::min(edges, VectorCoreNum());
    tiling.blockNum = blockNum;
    tiling.numEdges = edges;
    if (blockNum == 0U)
    {
        // not reachable: ValidRequest() requires numEdges >= 1 and VectorCoreNum() returns at least 1
        return tiling;
    }
    // 64-bit rounding: edges + blockNum - 1 would overflow u32 near INT32_MAX
    tiling.edgesPerCore = static_cast<uint32_t>((static_cast<uint64_t>(edges) + blockNum - 1U) / blockNum);
    tiling.dimIn1 = static_cast<uint32_t>(g.dimIn1);
    tiling.dimOut = static_cast<uint32_t>(g.dimOut);
    tiling.nPaths = static_cast<uint32_t>(g.nPaths);
    tiling.ytLen = static_cast<uint32_t>(g.ytLen);
    tiling.nIdx = static_cast<uint32_t>(g.nIdx);
    return tiling;
}

// The tiling copy must be ordered on the caller's stream. A blocking aclrtMemcpy writes into the
// workspace immediately, while kernels the caller queued earlier may still be running on memory a
// caching allocator has just handed out as this workspace (observed as a vector core exception with
// PyTorch as the caller). The async copy is queued behind those kernels; its pinned source buffer
// stays valid until the event recorded after it has completed.
struct TilingSlot
{
    MaceConvTpTiling* host = nullptr;
    aclrtEvent event = nullptr;
    bool pending = false;
};

std::mutex& SlotMutex()
{
    static std::mutex mutex;
    return mutex;
}

std::map<aclrtStream, std::vector<TilingSlot>>& SlotPool()
{
    static std::map<aclrtStream, std::vector<TilingSlot>> pool;
    return pool;
}

TilingSlot* AcquireSlot(std::vector<TilingSlot>& slots)
{
    for (TilingSlot& candidate : slots)
    {
        if (!candidate.pending)
        {
            return &candidate;
        }
        aclrtEventStatus status = ACL_EVENT_STATUS_NOT_READY;
        if (aclrtQueryEvent(candidate.event, &status) == ACL_SUCCESS && status == ACL_EVENT_STATUS_COMPLETE)
        {
            candidate.pending = false;
            return &candidate;
        }
    }
    TilingSlot fresh;
    void* host = nullptr;
    if (aclrtMallocHost(&host, sizeof(MaceConvTpTiling)) != ACL_SUCCESS || host == nullptr ||
        aclrtCreateEvent(&fresh.event) != ACL_SUCCESS)
    {
        if (host != nullptr)
        {
            aclrtFreeHost(host);
        }
        if (fresh.event != nullptr)
        {
            aclrtDestroyEvent(fresh.event);
        }
        return nullptr;
    }
    fresh.host = static_cast<MaceConvTpTiling*>(host);
    slots.push_back(fresh);
    return &slots.back();
}

int32_t StageTiling(void* workspace, const MaceConvTpTiling& tiling, aclrtStream stream)
{
    std::lock_guard<std::mutex> lock(SlotMutex());
    TilingSlot* slot = AcquireSlot(SlotPool()[stream]);
    if (slot == nullptr)
    {
        return ACL_ERROR_BAD_ALLOC;
    }
    *slot->host = tiling;
    const int32_t copied =
        aclrtMemcpyAsync(workspace, sizeof(tiling), slot->host, sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (copied != ACL_SUCCESS)
    {
        return copied;
    }
    // the copy is in flight: the slot is not reusable until its event has been recorded and completed
    slot->pending = true;
    return aclrtRecordEvent(slot->event, stream);
}

// Shared by the forward and backward entry points: validate, stage the tiling, launch. The
// launcher takes the block count, the stream, the device pointers and the workspace (tiling).
template <typename Launcher, typename... Args>
int32_t Run(void* const* pointers, uint32_t count, const Geometry& g, void* workspace, uint64_t workspaceSize,
            void* stream, Launcher launcher, Args... args)
{
    if (!ValidRequest(pointers, count, g, workspace, workspaceSize, stream))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const MaceConvTpTiling tiling = MakeTiling(g);
    const aclrtStream aclStream = reinterpret_cast<aclrtStream>(stream);
    const int32_t staged = StageTiling(workspace, tiling, aclStream);
    if (staged != ACL_SUCCESS)
    {
        return staged;
    }
    return static_cast<int32_t>(launcher(tiling.blockNum, aclStream, args..., workspace));
}
}  // namespace

extern "C" uint32_t aclrtlaunch_mace_conv_tp_fused_forward_kernel(uint32_t, aclrtStream, void*, void*, void*, void*,
                                                                  void*, void*, void*);
extern "C" uint32_t aclrtlaunch_mace_conv_tp_fused_backward_kernel(uint32_t, aclrtStream, void*, void*, void*, void*,
                                                                   void*, void*, void*, void*, void*, void*);

extern "C" uint64_t aclnnMaceConvTpFusedForwardGetWorkspaceSize(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t)
{
    return WorkspaceSize();
}

extern "C" int32_t aclnnMaceConvTpFusedForward(void* x, void* yt, void* w, void* plan, void* idx, void* out,
                                               int64_t numEdges, int64_t dimIn1, int64_t dimOut, int64_t nPaths,
                                               int64_t ytLen, int64_t nIdx, void* workspace, uint64_t workspaceSize,
                                               void* stream)
{
    void* pointers[] = {x, yt, w, plan, idx, out};
    const Geometry geometry{numEdges, dimIn1, dimOut, nPaths, ytLen, nIdx};
    return Run(pointers, 6U, geometry, workspace, workspaceSize, stream, aclrtlaunch_mace_conv_tp_fused_forward_kernel,
               x, yt, w, out, plan, idx);
}

extern "C" uint64_t aclnnMaceConvTpFusedBackwardGetWorkspaceSize(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t)
{
    return WorkspaceSize();
}

extern "C" int32_t aclnnMaceConvTpFusedBackward(void* gradOut, void* x, void* yt, void* w, void* plan, void* idx,
                                                void* gradX, void* gradW, void* gradYt, int64_t numEdges,
                                                int64_t dimIn1, int64_t dimOut, int64_t nPaths, int64_t ytLen,
                                                int64_t nIdx, void* workspace, uint64_t workspaceSize, void* stream)
{
    void* pointers[] = {gradOut, x, yt, w, plan, idx, gradX, gradW, gradYt};
    const Geometry geometry{numEdges, dimIn1, dimOut, nPaths, ytLen, nIdx};
    return Run(pointers, 9U, geometry, workspace, workspaceSize, stream, aclrtlaunch_mace_conv_tp_fused_backward_kernel,
               gradOut, x, yt, w, gradX, gradW, gradYt, plan, idx);
}
