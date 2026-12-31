# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the real smoke program with a deterministic Host ACL test double."""

import shutil
import subprocess
from pathlib import Path

import pytest

OP = Path(__file__).resolve().parents[2] / 'graph/edgepool_sorted_rank_contract_fused'
HEADER = r'''
#include <algorithm>
#include <cstddef>
#include <cstdint>
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 42;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 1, ACL_MEMCPY_DEVICE_TO_HOST = 2;
enum Scenario { Normal, AllocFail, SyncFail, UploadFail, DownloadFail, FreeFail, BadScore,
                ResetFail, DestroyFail, FinalizeFail, SyncAndResetFail };
struct State {
    int allocated, attempts, released, reclaimed, copies, resets, destroys, finals;
    bool live[8], active, pending, invalid;
};
static State state;
static Scenario mode;
alignas(32) static unsigned char storage[8][64];
int aclInit(void*) { return 0; }
int aclFinalize() {
    if (state.resets != 1) state.invalid = true;
    ++state.finals;
    return mode == FinalizeFail;
}
int aclrtSetDevice(int) { return 0; }
int aclrtResetDevice(int) {
    ++state.resets;
    if (mode == ResetFail || mode == SyncAndResetFail) return 1;
    // Model successful teardown of this sample's exclusively owned device.
    for (bool& live : state.live) {
        if (live) ++state.reclaimed;
        live = false;
    }
    state.active = state.pending = false;
    return 0;
}
int aclrtCreateStream(void** p) { *p = &state; state.active = true; return 0; }
int aclrtDestroyStream(void* stream) {
    if (stream != &state || !state.active || state.pending) state.invalid = true;
    ++state.destroys;
    if (mode == DestroyFail) return 1;
    state.active = false;
    return 0;
}
int aclrtSynchronizeStream(void* stream) {
    if (stream != &state || !state.active) state.invalid = true;
    if (mode == SyncFail || mode == SyncAndResetFail) return 1;
    state.pending = false;
    return 0;
}
int aclrtMalloc(void** p, size_t n, int) {
    if (state.allocated == 8 || n > 64 || (mode == AllocFail && state.allocated == 3)) return 1;
    state.live[state.allocated] = true;
    *p = storage[state.allocated++];
    return 0;
}
int aclrtFree(void* ptr) {
    ++state.attempts;
    for (int i = 0; i < state.allocated; ++i) {
        if (ptr != storage[i]) continue;
        if (state.pending || !state.live[i]) state.invalid = true;
        if (mode == FreeFail) return 1;
        state.live[i] = false;
        ++state.released;
        return 0;
    }
    state.invalid = true;
    return 1;
}
int aclrtMemcpy(void* dst, size_t capacity, const void* src, size_t n, int) {
    if (state.pending) state.invalid = true;
    ++state.copies;
    if (capacity < n || (mode == UploadFail && state.copies == 2) ||
        (mode == DownloadFail && state.copies == 7)) return 1;
    std::copy_n(static_cast<const unsigned char*>(src), n, static_cast<unsigned char*>(dst));
    return 0;
}
'''
DRIVER = r'''
#define main smoke_entry
#include "test_aclnn_edgepool_sorted_rank_contract_fused.cpp"
#undef main
uint64_t aclnnEdgepoolSortedRankContractFusedGetWorkspaceSize(int64_t, int64_t) { return 32; }
int32_t aclnnEdgepoolSortedRankContractFused(void*, void*, void*, void* cluster, void* selected,
    void* scores, void* counts, int64_t, int64_t, void*, uint64_t bytes, void*) {
    if (bytes < 32) return ACL_ERROR_INVALID_PARAM;
    int32_t groups[] = {1, 1, 0, 0}, edges[] = {2, 0}, sizes[] = {2, 2};
    state.pending = true;
    float values[] = {0.4F, mode == BadScore ? 0.0F : 0.2F};
    std::copy_n(groups, 4, static_cast<int32_t*>(cluster));
    std::copy_n(edges, 2, static_cast<int32_t*>(selected));
    std::copy_n(sizes, 2, static_cast<int32_t*>(counts));
    std::copy_n(values, 2, static_cast<float*>(scores));
    return 0;
}
bool cleanup_ok() {
    if (state.invalid || state.resets != 1 || state.finals != 1) return false;
    const int live = std::count(state.live, state.live + 8, true);
    if (state.allocated != (mode == AllocFail ? 3 : 8)) return false;
    if (state.released + state.reclaimed + live != state.allocated) return false;
    // A failed sync leaves work in flight. Only successful reset can retire it in this mock.
    if (mode == SyncAndResetFail) return state.pending && state.active && live == state.allocated;
    if (state.pending || state.active || live != 0) return false;
    if (mode == SyncFail) return state.reclaimed == state.allocated;
    if (state.destroys != 1 || state.attempts != state.allocated) return false;
    return mode == FreeFail ? state.reclaimed == state.allocated : state.released == state.allocated;
}
int main() {
    const int expected[] = {0, 3, 5, 4, 6, 10, 10, 11, 11, 11, 11};
    for (int i = Normal; i <= SyncAndResetFail; ++i) {
        mode = static_cast<Scenario>(i);
        state = {};
        if (smoke_entry() != expected[i]) return 10 + i;
        if (!cleanup_ok()) return 30 + i;
    }
    return 0;
}
'''


def test_edgepool_smoke_failure_paths(tmp_path):
    compiler = shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        pytest.skip('A Host C++ compiler is required.')
    (tmp_path / 'acl').mkdir()
    (tmp_path / 'acl/acl.h').write_text(HEADER, encoding='utf-8')
    source = tmp_path / 'edge.cpp'
    source.write_text(DRIVER, encoding='utf-8')
    binary = tmp_path / 'edge'
    subprocess.run([compiler, '-std=c++17', '-I', str(tmp_path), '-I', str(OP / 'examples'),
                    '-I', str(OP / 'op_host'), str(source), '-o', str(binary)], check=True, timeout=120)
    subprocess.run([str(binary)], check=True, timeout=15)
