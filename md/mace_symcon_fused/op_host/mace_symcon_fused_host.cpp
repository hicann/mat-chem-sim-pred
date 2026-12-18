/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mace_symcon_fused_host.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

#include "../mace_symcon_fused_tiling.h"
#include "acl/acl.h"

namespace
{
// Element counts of the buffers of one call.
struct Geometry
{
    int64_t numRows;
    int64_t nElem;
    int64_t dOut;
};

uint64_t WorkspaceSize() { return (sizeof(MaceSymconTiling) + 31U) / 32U * 32U; }

bool InRange(int64_t value, uint32_t low, uint32_t high)
{
    return value >= static_cast<int64_t>(low) && value <= static_cast<int64_t>(high);
}

// The kernels index eoff with one entry per element and support d_out of 1 or 3 components.
bool ValidGeometry(const Geometry& g)
{
    return InRange(g.numRows, 1U, static_cast<uint32_t>(INT32_MAX)) && InRange(g.nElem, 1U, MST_MAX_ELEM) &&
           (g.dOut == 1 || g.dOut == static_cast<int64_t>(MST_MAX_D_OUT));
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

MaceSymconTiling MakeTiling(const Geometry& g)
{
    MaceSymconTiling tiling{};
    // 64-bit rounding: numRows + MST_TILE - 1 would overflow u32 near INT32_MAX
    const uint64_t tiles = (static_cast<uint64_t>(g.numRows) + MST_TILE - 1U) / MST_TILE;
    tiling.blockNum = static_cast<uint32_t>(std::max<uint64_t>(1U, std::min<uint64_t>(tiles, VectorCoreNum())));
    tiling.numRows = static_cast<uint32_t>(g.numRows);
    tiling.nElem = static_cast<uint32_t>(g.nElem);
    tiling.dOut = static_cast<uint32_t>(g.dOut);
    return tiling;
}

// The tiling copy must be ordered on the caller's stream. A blocking aclrtMemcpy writes into the
// workspace immediately, while kernels the caller queued earlier may still be running on memory a
// caching allocator has just handed out as this workspace (observed as a vector core exception with
// PyTorch as the caller). The async copy is queued behind those kernels; its pinned source buffer
// stays valid until the event recorded after it has completed.
struct TilingSlot
{
    MaceSymconTiling* host = nullptr;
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
    if (aclrtMallocHost(&host, sizeof(MaceSymconTiling)) != ACL_SUCCESS || host == nullptr ||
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
    fresh.host = static_cast<MaceSymconTiling*>(host);
    slots.push_back(fresh);
    return &slots.back();
}

int32_t StageTiling(void* workspace, const MaceSymconTiling& tiling, aclrtStream stream)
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
    const MaceSymconTiling tiling = MakeTiling(g);
    const aclrtStream aclStream = reinterpret_cast<aclrtStream>(stream);
    const int32_t staged = StageTiling(workspace, tiling, aclStream);
    if (staged != ACL_SUCCESS)
    {
        return staged;
    }
    return static_cast<int32_t>(launcher(tiling.blockNum, aclStream, args..., workspace));
}
}  // namespace

extern "C" uint32_t aclrtlaunch_mace_symcon_fused_forward_kernel(uint32_t, aclrtStream, void*, void*, void*, void*,
                                                                 void*);
extern "C" uint32_t aclrtlaunch_mace_symcon_fused_backward_kernel(uint32_t, aclrtStream, void*, void*, void*, void*,
                                                                  void*, void*);

extern "C" uint64_t aclnnMaceSymconFusedForwardGetWorkspaceSize(int64_t, int64_t, int64_t) { return WorkspaceSize(); }

extern "C" int32_t aclnnMaceSymconFusedForward(void* xt, void* eoff, void* a, void* out, int64_t numRows, int64_t nElem,
                                               int64_t dOut, void* workspace, uint64_t workspaceSize, void* stream)
{
    void* pointers[] = {xt, eoff, a, out};
    const Geometry geometry{numRows, nElem, dOut};
    return Run(pointers, 4U, geometry, workspace, workspaceSize, stream, aclrtlaunch_mace_symcon_fused_forward_kernel,
               xt, eoff, a, out);
}

extern "C" uint64_t aclnnMaceSymconFusedBackwardGetWorkspaceSize(int64_t, int64_t, int64_t) { return WorkspaceSize(); }

extern "C" int32_t aclnnMaceSymconFusedBackward(void* xt, void* gradOut, void* eoff, void* a, void* gradXt,
                                                int64_t numRows, int64_t nElem, int64_t dOut, void* workspace,
                                                uint64_t workspaceSize, void* stream)
{
    void* pointers[] = {xt, gradOut, eoff, a, gradXt};
    const Geometry geometry{numRows, nElem, dOut};
    return Run(pointers, 5U, geometry, workspace, workspaceSize, stream, aclrtlaunch_mace_symcon_fused_backward_kernel,
               xt, gradOut, eoff, a, gradXt);
}
