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
 * gaff2_host.cpp
 *
 * GAFF2 Force Field — Host-Side Implementation
 *
 * Uses AscendCL standard API (aclrtBinaryLoad + aclrtLaunchKernel) to
 * load and launch the GAFF2 kernel binary on Ascend NPU.
 * The kernel binary is embedded directly from the compiled .so's .ascend.kernel section.
 */

#include "gaff2_host.h"

// ============================================================
// CANN Runtime API declarations (resolved from libascendc_runtime.a)
// ============================================================
extern "C" {
uint32_t RegisterAscendBinary(const char *fileBuf, size_t fileSize, uint32_t type, void **handle);
uint32_t LaunchAscendKernel(void *handle, const uint64_t key, const uint32_t blockDim,
                            void **args, uint32_t size, const void *stream);
int UnregisterAscendBinary(void *hdl);
}

// ============================================================
// GAFF2 Force Field Kernel Binary
// Binary format: raw ELF object file (device_aiv.o, no extra header)
// Source: gaff2_force_kernel_aiv_device_dir/device_aiv.o (8624 bytes)
// ============================================================
static const unsigned char gaff2_force_kernel_bin[] = {
#include "gaff2_device_aiv_bin.inc"
};
static const uint64_t gaff2_force_kernel_len = sizeof(gaff2_force_kernel_bin);

// The kernel name as embedded in the binary (from section name)
static const char* GAFF2_KERNEL_NAME = "gaff2_compute_forces_0";

// Registered handles (one-time global)
static void* g_kernel_handle = nullptr;
static bool g_kernel_loaded = false;

// ============================================================
// Initialize kernel binary registration — RegisterAscendBinary
// ============================================================
int32_t GAFF2Host_InitKernel() {
    if (g_kernel_loaded) return 0;

    // Register the kernel binary with type=1 (AIV kernel)
    uint32_t ret = RegisterAscendBinary(
        (const char*)gaff2_force_kernel_bin,
        gaff2_force_kernel_len,
        1,
        &g_kernel_handle
    );

    if (ret != 0 || !g_kernel_handle) {
        fprintf(stderr, "[GAFF2] FATAL: RegisterAscendBinary failed (ret=%u, handle=%p)\n",
                ret, g_kernel_handle);
        return -1;
    }

    fprintf(stdout, "[GAFF2] Kernel registered via RegisterAscendBinary (handle=%p, size=%llu)\n",
            g_kernel_handle, (unsigned long long)gaff2_force_kernel_len);
    g_kernel_loaded = true;
    return 0;
}

// ============================================================
// Kernel launch — called by GAFF2Host::ComputeForces
// ============================================================
// ============================================================
// Static overflow buffer — allocated ONCE, reused across all
// kernel launches.  Previous per-launch alloc/free cycle caused
// device memory fragmentation → double-free crash after ~200 calls.
// ============================================================
static void* g_overflow_dev = nullptr;

int32_t GAFF2Host_LaunchKernel(void* args, uint32_t argsSize, aclrtStream stream) {
    // CWE-120 fix: validate the opaque launch argument before copying its ABI bytes.
    if (args == nullptr || argsSize != sizeof(GAFF2ForceArgs)) return -1;

    if (!g_kernel_handle) {
        fprintf(stderr, "[GAFF2] Kernel handle is null\n");
        return -1;
    }

    // CRITICAL: The auto-gen host_stub structure is:
    //   struct { GAFF2ForceArgs args; void* __ascendc_overflow; }
    // which is sizeof(GAFF2ForceArgs) + 8 = 200 bytes.
    // The kernel entry takes GAFF2ForceArgs BY VALUE on the stack.
    // The runtime copies the full struct from host to kernel stack.
    // This is DIFFERENT from PUFF which passes {void* arguments, overflow}
    // and reads args from a device pointer. Here GAFF2ForceArgs is embedded
    // directly in the launch args block.

    // One-time allocation of overflow buffer (64 bytes, zero-init)
    if (!g_overflow_dev) {
        constexpr uint32_t overflow_size = 64;
        CHECK_ACL(aclrtMalloc(&g_overflow_dev, overflow_size, ACL_MEM_MALLOC_HUGE_FIRST), "Malloc overflow");
        // CWE-125 fix: initialize all overflow bytes directly on the device.
        if (aclrtMemset(g_overflow_dev, overflow_size, 0, overflow_size) != ACL_SUCCESS) {
            aclrtFree(g_overflow_dev);
            g_overflow_dev = nullptr;
            return -1;
        }
    }

    // We need to build: {GAFF2ForceArgs, void*} with correct alignment
    struct {
        GAFF2ForceArgs args;
        void* __ascendc_overflow;
    } __ascendc_args;

    // Copy args from caller
    std::copy_n(static_cast<const unsigned char*>(args), sizeof(__ascendc_args.args),
                reinterpret_cast<unsigned char*>(&__ascendc_args.args));
    __ascendc_args.__ascendc_overflow = g_overflow_dev;

    fprintf(stdout, "[GAFF2] Launch (wrapper_sz=%zu)...\n", sizeof(__ascendc_args));
    uint32_t ret = LaunchAscendKernel(g_kernel_handle, 0, 1,
        (void**)&__ascendc_args, sizeof(__ascendc_args), stream);
    fprintf(stdout, "[GAFF2] Launch ret=%u\n", ret);

    return (int32_t)ret;
}

// ============================================================
// GAFF2Host class implementation
// ============================================================

int32_t GAFF2Host::Initialize(
    int32_t n_atoms, int32_t n_types,
    int32_t n_bonds, int32_t n_angles, int32_t n_dihedrals,
    float box_size, float cutoff,
    float lj_14_scale, float coul_14_scale,
    float ewald_alpha,
    int32_t device_id)
{
    if (initialized_) return 0;
    if (n_atoms <= 0 || n_types < 0 || n_bonds < 0 || n_angles < 0 || n_dihedrals < 0) {
        fprintf(stderr, "[GAFF2] Invalid atom, type, or topology count\n");
        return -1;
    }
    device_id_ = device_id;
    const int32_t kernel_status = GAFF2Host_InitKernel();
    if (kernel_status != 0) return kernel_status;

    // Set config
    config_.ff_class = GAFF2;
    config_.nb_type = (ewald_alpha > 0.0f) ? LJ_PME : LJ_CUT;
    config_.bond_type = HARMONIC;
    config_.angle_type = HARMONIC_ANGLE;
    config_.dihedral_type = GAFF2_DIHEDRAL;
    config_.comb_rule = LORENTZ_BERTHELOT;
    config_.exclusion = BIJKL;

    config_.n_atoms     = n_atoms;
    config_.n_types     = n_types;
    config_.n_bonds     = n_bonds;
    config_.n_angles    = n_angles;
    config_.n_dihedrals = n_dihedrals;
    config_.n_impropers = 0;
    config_.n_bond_types = n_bonds > 0 ? 1 : 0;
    config_.n_angle_types = n_angles > 0 ? 1 : 0;
    config_.n_dihedral_types = n_dihedrals > 0 ? 1 : 0;
    config_.n_improper_types = 0;

    config_.box_size   = box_size;
    config_.half_box   = box_size * 0.5f;
    config_.inv_box    = 1.0f / box_size;
    config_.cutoff     = cutoff;
    config_.cutoff_sq  = cutoff * cutoff;
    config_.lj_14_scale   = lj_14_scale;
    config_.coul_14_scale = coul_14_scale;
    config_.ewald_alpha   = ewald_alpha;

    const int32_t buffer_status = AllocateBuffers();
    if (buffer_status != 0) {
        Finalize();
        return buffer_status;
    }
    initialized_ = true;
    return 0;
}

int32_t GAFF2Host::AllocateBuffers() {
    const size_t n_atoms = static_cast<size_t>(config_.n_atoms);
    const size_t n_types = static_cast<size_t>(config_.n_types);
    constexpr size_t dihedral_param_stride = 22;
    const size_t vector_bytes = n_atoms * 3 * sizeof(float);
    const size_t potential_bytes = 5 * sizeof(float);
    const size_t virial_bytes = 6 * sizeof(float);
    // CWE-190 fix: check the byte count before sizing the squared exclusion table.
    if (n_atoms > SIZE_MAX / sizeof(int32_t) / n_atoms) return -1;
    const size_t exclusion_bytes = n_atoms * n_atoms * sizeof(int32_t);

    coords_host_ = static_cast<float*>(malloc(vector_bytes));
    forces_host_ = static_cast<float*>(malloc(vector_bytes));
    pot_host_ = static_cast<float*>(malloc(potential_bytes));
    virial_host_ = static_cast<float*>(malloc(virial_bytes));
    if (!coords_host_ || !forces_host_ || !pot_host_ || !virial_host_) {
        fprintf(stderr, "[GAFF2] Failed to allocate host buffers\n");
        return -1;
    }

    CHECK_ACL(aclrtSetDevice(device_id_), "aclrtSetDevice");
    CHECK_ACL(aclrtCreateContext(&context_, device_id_), "aclrtCreateContext");
    CHECK_ACL(aclrtCreateStream(&stream_), "aclrtCreateStream");
    const struct {
        void** device;
        void** kernel;
        size_t bytes;
    } buffers[] = {
        {&coords_, &gm_.coords_gm, vector_bytes},
        {&types_, &gm_.types_gm, n_atoms * sizeof(int32_t)},
        {&bonds_, &gm_.bonds_gm, static_cast<size_t>(config_.n_bonds) * 6 * sizeof(int32_t)},
        {&angles_, &gm_.angles_gm, static_cast<size_t>(config_.n_angles) * 6 * sizeof(int32_t)},
        {&dihedrals_, &gm_.dihedrals_gm, static_cast<size_t>(config_.n_dihedrals) * 6 * sizeof(int32_t)},
        {&type_params_, &gm_.type_params_gm, n_types * 3 * sizeof(float)},
        {&bond_params_, &gm_.bond_params_gm, config_.n_bond_types * 4 * sizeof(float)},
        {&angle_params_, &gm_.angle_params_gm, config_.n_angle_types * 4 * sizeof(float)},
        {&dihedral_params_, &gm_.dihedral_params_gm, config_.n_dihedral_types * dihedral_param_stride * sizeof(float)},
        {&forces_, &gm_.forces_gm, vector_bytes},
        {&pot_, &gm_.pot_gm, potential_bytes},
        {&virial_, &gm_.virial_gm, virial_bytes},
        {&exclusion_, &gm_.exclusion_gm, exclusion_bytes},
    };
    for (const auto& buffer : buffers) {
        if (buffer.bytes != 0) {
            CHECK_ACL(aclrtMalloc(buffer.device, buffer.bytes, ACL_MEM_MALLOC_HUGE_FIRST), "Malloc GAFF2 buffer");
        }
        *buffer.kernel = *buffer.device;
    }
    // Default to normal interactions until an exclusion mask is uploaded.
    CHECK_ACL(aclrtMemset(exclusion_, exclusion_bytes, 0, exclusion_bytes), "Clear exclusion mask");
    return 0;
}

float GAFF2Host::ComputeForces() {
    if (!initialized_) return 0.0f;

    // Prepare argument struct for kernel
    GAFF2ForceArgs args;
    args.config = config_;
    args.gm = gm_;
    args.tile_start = 0;
    args.tile_end = config_.n_atoms;

    // Launch kernel
    int32_t ret = GAFF2Host_LaunchKernel(&args, sizeof(args), stream_);
    if (ret != 0) {
        fprintf(stderr, "[GAFF2] ComputeForces: kernel launch failed\n");
        return 0.0f;
    }

    // Synchronize
    aclrtSynchronizeStream(stream_);

    // Download results
    int32_t pot_sz = 5 * sizeof(float);
    aclrtMemcpy(pot_host_, pot_sz, pot_, pot_sz, ACL_MEMCPY_DEVICE_TO_HOST);

    int32_t forces_sz = config_.n_atoms * 3 * sizeof(float);
    aclrtMemcpy(forces_host_, forces_sz, forces_, forces_sz, ACL_MEMCPY_DEVICE_TO_HOST);

    int32_t virial_sz = 6 * sizeof(float);
    aclrtMemcpy(virial_host_, virial_sz, virial_, virial_sz, ACL_MEMCPY_DEVICE_TO_HOST);

    return pot_host_[0];
}

void GAFF2Host::Finalize() {
    const bool has_context = context_ != nullptr;
    void* const device_buffers[] = {coords_, types_, bonds_, angles_, dihedrals_, type_params_, bond_params_,
                                    angle_params_, dihedral_params_, forces_, pot_, virial_, exclusion_};
    for (void* buffer : device_buffers) {
        if (buffer != nullptr && aclrtFree(buffer) != ACL_SUCCESS) {
            fprintf(stderr, "[GAFF2] Failed to free a device buffer\n");
        }
    }
    free(coords_host_);
    free(forces_host_);
    free(pot_host_);
    free(virial_host_);

    if (stream_ && aclrtDestroyStream(stream_) != ACL_SUCCESS) {
        fprintf(stderr, "[GAFF2] Failed to destroy stream\n");
    }
    if (has_context && aclrtDestroyContext(context_) != ACL_SUCCESS) {
        fprintf(stderr, "[GAFF2] Failed to destroy context\n");
    }
    if (has_context && aclrtResetDevice(device_id_) != ACL_SUCCESS) {
        fprintf(stderr, "[GAFF2] Failed to reset device\n");
    }

    coords_ = bonds_ = angles_ = dihedrals_ = forces_ = pot_ = virial_ = nullptr;
    types_ = type_params_ = bond_params_ = angle_params_ = dihedral_params_ = nullptr;
    exclusion_ = nullptr;
    coords_host_ = forces_host_ = pot_host_ = virial_host_ = nullptr;
    stream_ = nullptr;
    context_ = nullptr;
    gm_ = {};
    initialized_ = false;
}
