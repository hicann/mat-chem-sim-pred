/*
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
#include "aclnn_radial_basis_batch.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

bool CheckAcl(aclError ret, const char* what)
{
    if (ret != ACL_SUCCESS) {
        std::cerr << "[FAIL] " << what << " ret=" << ret << "\n";
        return false;
    }
    return true;
}

aclTensor* MakeTensor(const std::vector<int64_t>& shape, aclDataType dtype, void* devPtr)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return aclCreateTensor(
        shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), devPtr);
}

double EvalRef(double d, int32_t idx, double rc, double rmin, int nIdx, int p)
{
    if (idx < 0 || d >= rc || !(rc > rmin) || rc <= 0.0) {
        return 0.0;
    }
    const double r = (d < rmin) ? rmin : d;
    const double span = rc - rmin;
    const double safeSpan = (span > 0.0) ? span : 1.0;
    const double safeRc = (rc > 0.0) ? rc : 1.0;
    const double u = (r - rmin) / safeSpan;
    const double c0 = std::sqrt(2.0 / safeSpan);
    const double s = (u == 0.0) ? (nIdx * kPi / safeSpan) : (std::sin(nIdx * kPi * u) / (r - rmin));
    return c0 * s * std::pow(1.0 - r / safeRc, p);
}

void FillRbfInputs(int64_t slots, bool fp16, float rc, float rmin, bool edgeMode,
                   std::vector<float>& hd, std::vector<uint16_t>& hdh, std::vector<int32_t>& hi)
{
    for (int64_t i = 0; i < slots; ++i) {
        float val = rmin + (rc - rmin) * (0.05f + 0.90f * static_cast<float>((i * 17) % 100) / 100.0f);
        int32_t iv = static_cast<int32_t>(i % 10);
        if (edgeMode) {
            const int64_t sel = i % 5;
            if (sel == 0) val = rmin;
            else if (sel == 1) val = rmin * 0.1f;
            else if (sel == 2) val = rc;
            else if (sel == 3) iv = -1;
            else val = rc - 1e-3f;
        } else if (i % 11 == 0) {
            iv = -1;
        }
        hd[static_cast<size_t>(i)] = val;
        if (fp16) {
            hdh[static_cast<size_t>(i)] = aclFloatToFloat16(val);
            hd[static_cast<size_t>(i)] = aclFloat16ToFloat(hdh[static_cast<size_t>(i)]);
        }
        hi[static_cast<size_t>(i)] = iv;
    }
}

struct RbfBuffers {
    void* dd = nullptr;
    void* di = nullptr;
    void* doPtr = nullptr;
    void* ws = nullptr;
    aclTensor* td = nullptr;
    aclTensor* ti = nullptr;
    aclTensor* to = nullptr;
    ~RbfBuffers()
    {
        if (td != nullptr) aclDestroyTensor(td);
        if (ti != nullptr) aclDestroyTensor(ti);
        if (to != nullptr) aclDestroyTensor(to);
        if (ws != nullptr) aclrtFree(ws);
        if (dd != nullptr) aclrtFree(dd);
        if (di != nullptr) aclrtFree(di);
        if (doPtr != nullptr) aclrtFree(doPtr);
    }
};

bool InvokeRbfAclnn(aclrtStream stream, RbfBuffers& buf, float rc, float rmin, int64_t nb, int64_t p)
{
    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    if (!CheckAcl(aclnnRadialBasisBatchGetWorkspaceSize(
            buf.td, buf.ti, static_cast<double>(rc), static_cast<double>(rmin), nb, p, buf.to, &wsSize, &exec),
                  "GetWS")) {
        return false;
    }
    if (wsSize > 0 && !CheckAcl(aclrtMalloc(&buf.ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws")) {
        return false;
    }
    return CheckAcl(aclnnRadialBasisBatch(buf.ws, wsSize, exec, stream), "aclnn") &&
           CheckAcl(aclrtSynchronizeStream(stream), "sync");
}

bool VerifyRbfFrob(const char* name, int64_t slots, int64_t nb, int64_t p, bool fp16,
                   float rc, float rmin, const std::vector<float>& hd,
                   const std::vector<int32_t>& hi, const std::vector<float>& ho)
{
    double errSq = 0.0;
    double refSq = 0.0;
    for (int64_t s = 0; s < slots; ++s) {
        for (int64_t f = 0; f < nb; ++f) {
            const double refVal = EvalRef(hd[static_cast<size_t>(s)], hi[static_cast<size_t>(s)],
                                          rc, rmin, static_cast<int>(f + 1), static_cast<int>(p));
            const double gotVal = static_cast<double>(ho[static_cast<size_t>(s * nb + f)]);
            if (!std::isfinite(gotVal)) {
                std::cerr << "[FAIL] " << name << " non-finite output\n";
                return false;
            }
            const double diff = gotVal - refVal;
            errSq += diff * diff;
            refSq += refVal * refVal;
        }
    }
    const double frobRel = (refSq > 0.0) ? std::sqrt(errSq / refSq) : std::sqrt(errSq);
    const double tol = fp16 ? 1e-3 : 1e-5;
    if (frobRel > tol) {
        std::cerr << "[FAIL] " << name << " frob_rel=" << frobRel << " > tol=" << tol << "\n";
        return false;
    }
    std::cout << "[PASS] " << name << " (frob_rel=" << frobRel << ")\n";
    return true;
}

bool RunCase(
    aclrtStream stream, const char* name,
    int64_t b, int64_t n, int64_t k, bool fp16, float rc, float rmin, int64_t nb, int64_t p, bool edgeMode)
{
    const int64_t slots = b * n * k;
    std::vector<float> hd(static_cast<size_t>(slots));
    std::vector<uint16_t> hdh(static_cast<size_t>(slots));
    std::vector<int32_t> hi(static_cast<size_t>(slots));
    FillRbfInputs(slots, fp16, rc, rmin, edgeMode, hd, hdh, hi);
    const size_t elemSz = fp16 ? 2U : 4U;
    const size_t dBytes = static_cast<size_t>(slots) * elemSz;
    const size_t iBytes = static_cast<size_t>(slots) * 4U;
    const size_t oCnt = static_cast<size_t>(slots) * static_cast<size_t>(nb);
    const size_t oBytes = oCnt * elemSz;
    RbfBuffers buf;
    if (!CheckAcl(aclrtMalloc(&buf.dd, dBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc d") ||
        !CheckAcl(aclrtMalloc(&buf.di, iBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc i") ||
        !CheckAcl(aclrtMalloc(&buf.doPtr, oBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc o") ||
        !CheckAcl(aclrtMemcpy(buf.dd, dBytes, fp16 ? static_cast<void*>(hdh.data()) : static_cast<void*>(hd.data()),
                              dBytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D d") ||
        !CheckAcl(aclrtMemcpy(buf.di, iBytes, hi.data(), iBytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D i")) {
        return false;
    }
    buf.td = MakeTensor({b, n, k}, fp16 ? ACL_FLOAT16 : ACL_FLOAT, buf.dd);
    buf.ti = MakeTensor({b, n, k}, ACL_INT32, buf.di);
    buf.to = MakeTensor({b, n, k, nb}, fp16 ? ACL_FLOAT16 : ACL_FLOAT, buf.doPtr);
    if (buf.td == nullptr || buf.ti == nullptr || buf.to == nullptr ||
        !InvokeRbfAclnn(stream, buf, rc, rmin, nb, p)) {
        return false;
    }
    std::vector<float> ho(oCnt);
    std::vector<uint16_t> hoh(oCnt);
    if (!CheckAcl(aclrtMemcpy(fp16 ? static_cast<void*>(hoh.data()) : static_cast<void*>(ho.data()),
                              oBytes, buf.doPtr, oBytes, ACL_MEMCPY_DEVICE_TO_HOST), "D2H o")) {
        return false;
    }
    if (fp16) {
        for (size_t idx = 0; idx < oCnt; ++idx) {
            ho[idx] = aclFloat16ToFloat(hoh[idx]);
        }
    }
    return VerifyRbfFrob(name, slots, nb, p, fp16, rc, rmin, hd, hi, ho);
}

}  // namespace

int main(int argc, char** argv)
{
    int device = (argc >= 2) ? std::atoi(argv[1]) : 0;
    if (argc < 2) {
        if (const char* envDev = std::getenv("MATCHEM_SMOKE_DEVICE")) {
            device = std::atoi(envDev);
        }
    }
    if (!CheckAcl(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    aclrtStream stream = nullptr;
    if (!CheckAcl(aclrtSetDevice(device), "setDevice") || !CheckAcl(aclrtCreateStream(&stream), "createStream")) {
        aclFinalize();
        return 1;
    }
    bool allOk = true;
    allOk &= RunCase(stream, "fp32_basic_nb8_p5", 2, 16, 8, false, 5.0f, 0.5f, 8, 5, false);
    allOk &= RunCase(stream, "fp32_nb1_p5", 1, 8, 8, false, 5.0f, 0.5f, 1, 5, false);
    allOk &= RunCase(stream, "fp32_nb16_p4_edges", 2, 8, 8, false, 8.0f, 0.5f, 16, 4, true);
    allOk &= RunCase(stream, "fp32_unaligned_K13_nb13", 3, 7, 13, false, 5.0f, 0.5f, 13, 5, true);
    allOk &= RunCase(stream, "fp16_nb16_rc8", 2, 16, 8, true, 8.0f, 0.5f, 16, 5, true);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return allOk ? 0 : 1;
}
