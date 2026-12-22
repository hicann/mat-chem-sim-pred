/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * ewald_host.cpp
 *
 * Ewald Reciprocal Sum — Host-Side Implementation
 *
 * Uses RegisterAscendBinary + LaunchAscendKernel.
 * The kernel binary is embedded from libewald_reciprocal_kernel.so's
 * .ascend.kernel section, or directly from device_aiv.o.
 */

#include "ewald_host.h"
#include <algorithm>

// ============================================================
// CANN Runtime API
// ============================================================
extern "C" {
uint32_t RegisterAscendBinary(const char *fileBuf, size_t fileSize, uint32_t type, void **handle);
uint32_t LaunchAscendKernel(void *handle, const uint64_t key, const uint32_t blockDim,
                            void **args, uint32_t size, const void *stream);
int UnregisterAscendBinary(void *hdl);
}

// ============================================================
// Embedded kernel binary (placeholder — will be auto-generated)
// ============================================================
static const unsigned char ewald_reciprocal_kernel_bin[] = {
#include "ewald_device_aiv_bin.inc"
};
static const uint64_t ewald_reciprocal_kernel_len = sizeof(ewald_reciprocal_kernel_bin);

// Registered handle
static void* g_ewald_handle = nullptr;
static bool g_ewald_loaded = false;

// ============================================================
// Initialize kernel binary
// ============================================================
static int32_t EwaldHost_InitKernel() {
    if (g_ewald_loaded) return 0;

    uint32_t ret = RegisterAscendBinary(
        (const char*)ewald_reciprocal_kernel_bin,
        ewald_reciprocal_kernel_len,
        1,
        &g_ewald_handle
    );

    if (ret != 0 || !g_ewald_handle) {
        fprintf(stderr, "[Ewald] FATAL: RegisterAscendBinary failed (ret=%u)\n", ret);
        return -1;
    }

    fprintf(stdout, "[Ewald] Kernel registered (handle=%p, size=%llu)\n",
            g_ewald_handle, (unsigned long long)ewald_reciprocal_kernel_len);
    g_ewald_loaded = true;
    return 0;
}

// ============================================================
// Launch kernel
// ============================================================
static int32_t EwaldHost_LaunchKernel(void* args, uint32_t argsSize, aclrtStream stream) {
    // CWE-120 fix: validate the opaque launch argument before copying its ABI bytes.
    if (args == nullptr || argsSize != sizeof(EwaldForceArgs)) return -1;

    if (!g_ewald_handle) return -1;
    if (stream == nullptr) return -1;

    void* overflow_dev = nullptr;
    aclError aclRet = aclrtMalloc(&overflow_dev, 8, ACL_MEM_MALLOC_HUGE_FIRST);
    if (aclRet != ACL_SUCCESS || overflow_dev == nullptr) {
        fprintf(stderr, "[Ewald] aclrtMalloc overflow buffer failed (ret=%d)\n", (int32_t)aclRet);
        return -1;
    }
    uint64_t zero = 0;
    aclRet = aclrtMemcpy(overflow_dev, 8, &zero, 8, ACL_MEMCPY_HOST_TO_DEVICE);
    if (aclRet != ACL_SUCCESS) {
        fprintf(stderr, "[Ewald] aclrtMemcpy overflow buffer failed (ret=%d)\n", (int32_t)aclRet);
        aclrtFree(overflow_dev);
        return -1;
    }

    struct {
        EwaldForceArgs args;
        void* __ascendc_overflow;
    } __args;

    std::copy_n(static_cast<const unsigned char*>(args), sizeof(__args.args),
                reinterpret_cast<unsigned char*>(&__args.args));
    __args.__ascendc_overflow = overflow_dev;

    uint32_t ret = LaunchAscendKernel(g_ewald_handle, 0, 1,
        (void**)&__args, sizeof(__args), stream);

    // The kernel may still write the overflow flag asynchronously: wait for the
    // stream to drain before releasing the device buffer to avoid a UAF.
    aclError syncRet = aclrtSynchronizeStream(stream);
    if (syncRet == ACL_SUCCESS) {
        aclrtFree(overflow_dev);
    }

    if (ret != 0) {
        fprintf(stderr, "[Ewald] LaunchAscendKernel failed (ret=%u)\n", ret);
        return (int32_t)ret;
    }
    if (syncRet != ACL_SUCCESS) {
        fprintf(stderr, "[Ewald] aclrtSynchronizeStream failed (ret=%d)\n", (int32_t)syncRet);
        return -1;
    }
    return 0;
}

// ============================================================
// EwaldHost implementation
// ============================================================

namespace {

struct EwaldBufferSizes {
    int32_t coords      = 0;
    int32_t types       = 0;
    int32_t type_params = 0;
    int32_t pot         = 0;
};

int32_t ValidateEwaldInitParams(int32_t n_atoms, int32_t n_types, float box_size)
{
    if (n_atoms <= 0 || n_types <= 0 || !std::isfinite(box_size) || box_size <= 0.0f) {
        fprintf(stderr, "[Ewald] Initialize rejected invalid params (n_atoms=%d, n_types=%d, box_size=%f)\n",
                n_atoms, n_types, box_size);
        return -1;
    }
    return 0;
}

bool ComputeEwaldBufferSizes(int32_t n_atoms, int32_t n_types, EwaldBufferSizes& sizes)
{
    const int64_t coords_sz64      = static_cast<int64_t>(n_atoms) * 3 * static_cast<int64_t>(sizeof(float));
    const int64_t types_sz64       = static_cast<int64_t>(n_atoms) * static_cast<int64_t>(sizeof(int32_t));
    const int64_t type_params_sz64 = static_cast<int64_t>(n_types) * 3 * static_cast<int64_t>(sizeof(float));
    const int64_t pot_sz64         = 3 * static_cast<int64_t>(sizeof(float));
    if (coords_sz64 > INT32_MAX || types_sz64 > INT32_MAX || type_params_sz64 > INT32_MAX) {
        fprintf(stderr, "[Ewald] Initialize rejected buffer size overflow\n");
        return false;
    }
    sizes.coords      = static_cast<int32_t>(coords_sz64);
    sizes.types       = static_cast<int32_t>(types_sz64);
    sizes.type_params = static_cast<int32_t>(type_params_sz64);
    sizes.pot         = static_cast<int32_t>(pot_sz64);
    return true;
}

} // namespace

int32_t EwaldHost::Initialize(
    int32_t n_atoms, int32_t n_types,
    float box_size, float ewald_alpha, float kmax,
    int32_t device_id,
    aclrtContext external_context,
    aclrtStream external_stream)
{
    if (initialized_) return 0;
    if (ValidateEwaldInitParams(n_atoms, n_types, box_size) != 0) return -1;

    device_id_ = device_id;

    if (!g_ewald_loaded) {
        int32_t ret = EwaldHost_InitKernel();
        if (ret != 0) return ret;
    }

    EwaldBufferSizes sizes;
    if (!ComputeEwaldBufferSizes(n_atoms, n_types, sizes)) return -1;

    pot_host_ = (float*)malloc(sizes.pot);
    if (pot_host_ == nullptr) {
        fprintf(stderr, "[Ewald] malloc pot_host_ failed\n");
        return -1;
    }

    if (InitContextAndStream(device_id, external_context, external_stream) != 0) {
        free(pot_host_);
        pot_host_ = nullptr;
        return -1;
    }
    if (AllocDeviceBuffers(sizes.coords, sizes.types, sizes.type_params, sizes.pot) != 0) {
        ReleaseInitResources();
        return -1;
    }

    config_.n_atoms     = n_atoms;
    config_.n_types     = n_types;
    config_.box_size    = box_size;
    config_.half_box    = box_size * 0.5f;
    config_.inv_box     = 1.0f / box_size;
    config_.volume      = box_size * box_size * box_size;
    config_.ewald_alpha = ewald_alpha;
    config_.kmax        = kmax;

    // Setup GM (forces will be linked separately)
    gm_.coords_gm       = coords_;
    gm_.types_gm        = types_;
    gm_.type_params_gm  = type_params_;
    gm_.forces_gm       = nullptr;  // must be set via LinkGMForces
    gm_.pot_gm          = pot_;

    initialized_ = true;
    return 0;
}

int32_t EwaldHost::InitContextAndStream(
    int32_t device_id,
    aclrtContext external_context,
    aclrtStream external_stream)
{
    // Use external context/stream if provided, otherwise create our own
    if (external_context && external_stream) {
        context_ = external_context;
        stream_ = external_stream;
        owns_context_ = false;
        owns_stream_ = false;
        return 0;
    }

    if (aclrtSetDevice(device_id) != ACL_SUCCESS) {
        fprintf(stderr, "[Ewald] aclrtSetDevice failed\n");
        return -1;
    }
    aclrtContext ctx = nullptr;
    if (aclrtCreateContext(&ctx, device_id) != ACL_SUCCESS || ctx == nullptr) {
        fprintf(stderr, "[Ewald] aclrtCreateContext failed\n");
        return -1;
    }
    context_ = ctx;
    owns_context_ = true;
    if (aclrtCreateStream(&stream_) != ACL_SUCCESS || stream_ == nullptr) {
        fprintf(stderr, "[Ewald] aclrtCreateStream failed\n");
        aclrtDestroyContext(context_);
        context_ = nullptr;
        owns_context_ = false;
        return -1;
    }
    owns_stream_ = true;
    return 0;
}

int32_t EwaldHost::AllocDeviceBuffers(
    int32_t coords_sz, int32_t types_sz,
    int32_t type_params_sz, int32_t pot_sz)
{
    // Allocate device memory (not forces — linked externally)
    if (coords_sz > 0 &&
        (aclrtMalloc(&coords_, coords_sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || coords_ == nullptr)) {
        fprintf(stderr, "[Ewald] aclrtMalloc coords_ failed\n");
        return -1;
    }
    if (types_sz > 0 &&
        (aclrtMalloc(&types_, types_sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || types_ == nullptr)) {
        fprintf(stderr, "[Ewald] aclrtMalloc types_ failed\n");
        return -1;
    }
    if (type_params_sz > 0 &&
        (aclrtMalloc(&type_params_, type_params_sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
         type_params_ == nullptr)) {
        fprintf(stderr, "[Ewald] aclrtMalloc type_params_ failed\n");
        return -1;
    }
    if (aclrtMalloc(&pot_, pot_sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || pot_ == nullptr) {
        fprintf(stderr, "[Ewald] aclrtMalloc pot_ failed\n");
        return -1;
    }
    return 0;
}

void EwaldHost::ReleaseInitResources()
{
    if (coords_) aclrtFree(coords_);
    if (types_) aclrtFree(types_);
    if (type_params_) aclrtFree(type_params_);
    if (pot_) aclrtFree(pot_);
    if (pot_host_) free(pot_host_);
    // Only destroy context/stream if we own them
    if (owns_stream_ && stream_) aclrtDestroyStream(stream_);
    if (owns_context_ && context_) aclrtDestroyContext(context_);

    coords_ = nullptr;
    types_ = nullptr;
    type_params_ = nullptr;
    pot_ = nullptr;
    pot_host_ = nullptr;
    stream_ = nullptr;
    context_ = nullptr;
    owns_context_ = true;
    owns_stream_ = true;
}

int32_t EwaldHost::SetCoordinates(const float* host_coords) {
    if (!initialized_) return -1;
    int32_t sz = config_.n_atoms * 3 * sizeof(float);
    aclError ret = aclrtMemcpy(coords_, sz, host_coords, sz, ACL_MEMCPY_HOST_TO_DEVICE);
    return (ret == ACL_SUCCESS) ? 0 : -1;
}

int32_t EwaldHost::SetAtomTypes(const int32_t* host_types) {
    if (!initialized_) return -1;
    int32_t sz = config_.n_atoms * sizeof(int32_t);
    aclError ret = aclrtMemcpy(types_, sz, host_types, sz, ACL_MEMCPY_HOST_TO_DEVICE);
    return (ret == ACL_SUCCESS) ? 0 : -1;
}

int32_t EwaldHost::SetTypeParams(const float* host_type_params, int32_t n_types) {
    if (!initialized_) return -1;
    int32_t sz = n_types * 3 * sizeof(float);
    aclError ret = aclrtMemcpy(type_params_, sz, host_type_params, sz, ACL_MEMCPY_HOST_TO_DEVICE);
    return (ret == ACL_SUCCESS) ? 0 : -1;
}

float EwaldHost::ComputeForces() {
    if (!initialized_ || !forces_) {
        fprintf(stderr, "[Ewald] Not initialized or forces not linked\n");
        return 0.0f;
    }

    gm_.forces_gm = forces_;

    EwaldForceArgs args;
    args.config = config_;
    args.gm = gm_;
    args.tile_start = 0;
    args.tile_end = config_.n_atoms;

    int32_t ret = EwaldHost_LaunchKernel(&args, sizeof(args), stream_);
    if (ret != 0) {
        fprintf(stderr, "[Ewald] Kernel launch failed\n");
        return 0.0f;
    }

    aclrtSynchronizeStream(stream_);

    int32_t pot_sz = 3 * sizeof(float);
    aclrtMemcpy(pot_host_, pot_sz, pot_, pot_sz, ACL_MEMCPY_DEVICE_TO_HOST);

    return pot_host_[2];  // total electrostatic
}

void EwaldHost::Finalize() {
    if (!initialized_) return;

    ReleaseInitResources();
    forces_ = nullptr;  // linked, NOT owned — only drop the reference
    initialized_ = false;
}
