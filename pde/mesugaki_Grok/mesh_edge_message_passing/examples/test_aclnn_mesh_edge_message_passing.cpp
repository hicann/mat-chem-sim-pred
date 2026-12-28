/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "mesh_edge_message_passing_host.h"

namespace {

void MempTestCheck(aclError status, const char* tag)
{
    if (status != ACL_SUCCESS) {
        std::cerr << "[MEMP] " << tag << " failed: " << status << "\n";
        std::exit(1);
    }
}

void* MempTestAllocUpload(const void* hostSrc, size_t nBytes)
{
    void* devPtr = nullptr;
    MempTestCheck(aclrtMalloc(&devPtr, nBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    if (hostSrc != nullptr) {
        MempTestCheck(aclrtMemcpy(devPtr, nBytes, hostSrc, nBytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D");
    }
    return devPtr;
}

struct MempTestDevState {
    void* dNode = nullptr;
    void* dEi = nullptr;
    void* dEa = nullptr;
    void* dWe = nullptr;
    void* dBe = nullptr;
    void* dWn = nullptr;
    void* dBn = nullptr;
    void* dNo = nullptr;
    void* dEo = nullptr;
};

MempTestDevState MempTestStageInputs()
{
    const std::vector<float> node = {1.0f, 0.0f, 0.0f, 2.0f};
    const std::vector<int32_t> ei = {0, 1};
    const std::vector<float> ea = {0.5f};
    const std::vector<float> we(5, 1.0f);
    const std::vector<float> be(1, 0.0f);
    const std::vector<float> wn(6, 1.0f);
    const std::vector<float> bn(2, 0.0f);
    MempTestDevState st{};
    st.dNode = MempTestAllocUpload(node.data(), node.size() * sizeof(float));
    st.dEi = MempTestAllocUpload(ei.data(), ei.size() * sizeof(int32_t));
    st.dEa = MempTestAllocUpload(ea.data(), ea.size() * sizeof(float));
    st.dWe = MempTestAllocUpload(we.data(), we.size() * sizeof(float));
    st.dBe = MempTestAllocUpload(be.data(), be.size() * sizeof(float));
    st.dWn = MempTestAllocUpload(wn.data(), wn.size() * sizeof(float));
    st.dBn = MempTestAllocUpload(bn.data(), bn.size() * sizeof(float));
    st.dNo = MempTestAllocUpload(nullptr, 4 * sizeof(float));
    st.dEo = MempTestAllocUpload(nullptr, 1 * sizeof(float));
    return st;
}

void MempTestFreeState(const MempTestDevState& st)
{
    void* const ptrs[] = {st.dNode, st.dEi, st.dEa, st.dWe, st.dBe, st.dWn, st.dBn, st.dNo, st.dEo};
    for (void* p : ptrs) {
        (void)aclrtFree(p);
    }
}

}  // namespace

int main(int argc, char** argv)
{
    const int devId = argc > 1 ? std::atoi(argv[1]) : 0;
    MempTestCheck(aclInit(nullptr), "aclInit");
    MempTestCheck(aclrtSetDevice(devId), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    MempTestCheck(aclrtCreateStream(&stream), "aclrtCreateStream");

    const MempTestDevState st = MempTestStageInputs();
    const int32_t ret = aclnnMeshEdgeMessagePassing(
        st.dNode, st.dEi, st.dEa, st.dWe, st.dBe, st.dWn, st.dBn, st.dNo, st.dEo,
        2, 1, 2, 1, 0, true, 20, stream);
    int exitCode = 0;
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnMeshEdgeMessagePassing failed, ret=" << ret << "\n";
        exitCode = 1;
    } else {
        std::vector<float> nodeOut(4, 0.0f);
        std::vector<float> edgeOut(1, 0.0f);
        MempTestCheck(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
        MempTestCheck(aclrtMemcpy(nodeOut.data(), 16, st.dNo, 16, ACL_MEMCPY_DEVICE_TO_HOST), "D2H nodeOut");
        MempTestCheck(aclrtMemcpy(edgeOut.data(), 4, st.dEo, 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H edgeOut");
        if (std::fabs(edgeOut[0] - 3.5f) > 1e-5f || std::fabs(nodeOut[3] - 7.5f) > 1e-5f) {
            std::cerr << "Mesh smoke mismatch: e=" << edgeOut[0] << " n11=" << nodeOut[3] << "\n";
            exitCode = 1;
        } else {
            std::cout << "MeshEdgeMessagePassing ACL smoke OK.\n";
        }
    }
    MempTestFreeState(st);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(devId);
    (void)aclFinalize();
    return exitCode;
}
