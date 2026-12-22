/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../../common/acl_smoke_utils.h"
#if __has_include("aclnn_mace_sma_bwd.h")
#include "aclnn_mace_sma_bwd.h"
#else
#include "op_host/mace_sma_bwd_host.h"
#endif

using namespace mace_off_smoke;
namespace
{
constexpr int64_t N = 2, E = 3, U = 96, L = 16, WS = 384, OD = 1536;
constexpr int64_t D[4] = {1, 3, 5, 7}, OFF[4] = {0, 96, 384, 864}, YOFF[4] = {0, 1, 4, 9};

std::vector<int32_t> InversePermutation()
{
    std::vector<int32_t> inv(OD);
    for (int64_t b = 0; b < 4; ++b)
    {
        for (int64_t u = 0; u < U; ++u)
        {
            for (int64_t m = 0; m < D[b]; ++m)
            {
                const int64_t p = YOFF[b] + m;
                inv[p * U + u] = static_cast<int32_t>((OFF[b] + u * D[b] + m) * sizeof(float));
            }
        }
    }
    return inv;
}

struct HostCase
{
    std::vector<float> go = std::vector<float>(N * OD);
    std::vector<float> x = std::vector<float>(N * U);
    std::vector<float> y = std::vector<float>(E * L);
    std::vector<float> w = std::vector<float>(E * WS);
    std::vector<int32_t> snd = {0, 1, 0};
    std::vector<int32_t> rcv = {1, 1, 0};
    std::vector<int32_t> off = {0, 1, 3};
    std::vector<int32_t> ce = {2, 0, 1};
    std::vector<int32_t> cs = {0, 0, 1};
    std::vector<int32_t> sndOff = {0, 2, 3};
    std::vector<int32_t> sndE = {0, 2, 1};
    std::vector<int32_t> inv = InversePermutation();
};

void FillModulo(std::vector<float>& values, size_t modulus, int offset, float scale)
{
    // CWE-369 fix: reject zero before using modulus as the remainder divisor.
    if (modulus == 0) throw std::invalid_argument("FillModulo modulus must be positive");
    for (size_t i = 0; i < values.size(); ++i)
    {
        values[i] = static_cast<float>(static_cast<int>(i % modulus) - offset) * scale;
    }
}

HostCase BuildTestCase()
{
    HostCase host;
    FillModulo(host.go, 19, 9, 0.005F);
    FillModulo(host.x, 17, 8, 0.01F);
    FillModulo(host.y, 13, 6, 0.02F);
    FillModulo(host.w, 11, 5, 0.01F);
    return host;
}

struct DeviceBuffers
{
    DeviceBuffer go;
    DeviceBuffer x;
    DeviceBuffer y;
    DeviceBuffer w;
    DeviceBuffer off;
    DeviceBuffer ce;
    DeviceBuffer cs;
    DeviceBuffer sndOff;
    DeviceBuffer sndE;
    DeviceBuffer inv;
    DeviceBuffer gx;
    DeviceBuffer gw;
    DeviceBuffer gy;
};

bool UploadDenseInputs(const HostCase& host, DeviceBuffers& device)
{
    return Upload(device.go, host.go, host.go.size()) && Upload(device.x, host.x, host.x.size()) &&
           Upload(device.y, host.y, host.y.size()) && Upload(device.w, host.w, host.w.size());
}

bool UploadCsrInputs(const HostCase& host, DeviceBuffers& device)
{
    return Upload(device.off, host.off, 16) && Upload(device.ce, host.ce, 8) && Upload(device.cs, host.cs, 8) &&
           Upload(device.sndOff, host.sndOff, 16) && Upload(device.sndE, host.sndE, 8) &&
           Upload(device.inv, host.inv, host.inv.size());
}

bool AllocateOutputs(const HostCase& host, DeviceBuffers& device)
{
    return Allocate(device.gx, host.x.size() * sizeof(float)) && Allocate(device.gw, host.w.size() * sizeof(float)) &&
           Allocate(device.gy, host.y.size() * sizeof(float));
}

bool PrepareBuffers(const HostCase& host, DeviceBuffers& device)
{
    return UploadDenseInputs(host, device) && UploadCsrInputs(host, device) && AllocateOutputs(host, device);
}

struct DeviceCase
{
    explicit DeviceCase(DeviceBuffers& buffers)
        : goT{CreateTensor({N, OD}, ACL_FLOAT, buffers.go.ptr)},
          xT{CreateTensor({N, U}, ACL_FLOAT, buffers.x.ptr)},
          yT{CreateTensor({E, L}, ACL_FLOAT, buffers.y.ptr)},
          wT{CreateTensor({E, WS}, ACL_FLOAT, buffers.w.ptr)},
          offT{CreateTensor({N + 1}, ACL_INT32, buffers.off.ptr)},
          ceT{CreateTensor({E}, ACL_INT32, buffers.ce.ptr)},
          csT{CreateTensor({E}, ACL_INT32, buffers.cs.ptr)},
          soT{CreateTensor({N + 1}, ACL_INT32, buffers.sndOff.ptr)},
          seT{CreateTensor({E}, ACL_INT32, buffers.sndE.ptr)},
          invT{CreateTensor({OD}, ACL_INT32, buffers.inv.ptr)},
          gxT{CreateTensor({N, U}, ACL_FLOAT, buffers.gx.ptr)},
          gwT{CreateTensor({E, WS}, ACL_FLOAT, buffers.gw.ptr)},
          gyT{CreateTensor({E, L}, ACL_FLOAT, buffers.gy.ptr)}
    {
    }

    bool DenseTensorsValid() const { return goT.ptr && xT.ptr && yT.ptr && wT.ptr; }
    bool CsrTensorsValid() const { return offT.ptr && ceT.ptr && csT.ptr && soT.ptr && seT.ptr && invT.ptr; }
    bool OutputsValid() const { return gxT.ptr && gwT.ptr && gyT.ptr; }
    bool Valid() const { return DenseTensorsValid() && CsrTensorsValid() && OutputsValid(); }

    TensorHandle goT;
    TensorHandle xT;
    TensorHandle yT;
    TensorHandle wT;
    TensorHandle offT;
    TensorHandle ceT;
    TensorHandle csT;
    TensorHandle soT;
    TensorHandle seT;
    TensorHandle invT;
    TensorHandle gxT;
    TensorHandle gwT;
    TensorHandle gyT;
    DeviceBuffer workspace;
    ExecutorHandle executor;
    uint64_t workspaceSize = 0;
};

bool ExecuteValidCase(DeviceCase& device, AclContext& context)
{
    if (aclnnMaceSmaBwdGetWorkspaceSize(device.goT.ptr, device.xT.ptr, device.yT.ptr, device.wT.ptr, device.offT.ptr,
                                        device.ceT.ptr, device.csT.ptr, device.soT.ptr, device.seT.ptr, device.invT.ptr,
                                        device.gxT.ptr, device.gwT.ptr, device.gyT.ptr, &device.workspaceSize,
                                        &device.executor.ptr) != ACL_SUCCESS)
        return false;
    std::cout << "public workspace bytes: " << device.workspaceSize << "\n";
    return Allocate(device.workspace, device.workspaceSize) &&
           aclnnMaceSmaBwd(device.workspace.ptr, device.workspaceSize, device.executor.ptr, context.stream) ==
               ACL_SUCCESS &&
           aclrtSynchronizeStream(context.stream) == ACL_SUCCESS;
}

struct HostOutputs
{
    std::vector<float> gx = std::vector<float>(N * U);
    std::vector<float> gw = std::vector<float>(E * WS);
    std::vector<float> gy = std::vector<float>(E * L);
};

bool Download(const DeviceBuffer& source, std::vector<float>& destination)
{
    const size_t bytes = destination.size() * sizeof(float);
    return aclrtMemcpy(destination.data(), bytes, source.ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}

bool DownloadOutputs(const DeviceBuffers& device, HostOutputs& outputs)
{
    return Download(device.gx, outputs.gx) && Download(device.gw, outputs.gw) && Download(device.gy, outputs.gy);
}

struct ReferenceOutputs
{
    std::vector<double> gx = std::vector<double>(N * U, 0.0);
    std::vector<double> gw = std::vector<double>(E * WS, 0.0);
    std::vector<double> gy = std::vector<double>(E * L, 0.0);
};

void ComputeEdgeReference(const HostCase& host, std::vector<double>& gxe, ReferenceOutputs& reference)
{
    for (int64_t e = 0; e < E; ++e)
    {
        for (int64_t b = 0; b < 4; ++b)
        {
            for (int64_t u = 0; u < U; ++u)
            {
                for (int64_t m = 0; m < D[b]; ++m)
                {
                    const double g = host.go[host.rcv[e] * OD + OFF[b] + u * D[b] + m];
                    const double xv = host.x[host.snd[e] * U + u];
                    const double wv = host.w[e * WS + 96 * b + u];
                    const double yv = host.y[e * L + YOFF[b] + m];
                    reference.gw[e * WS + 96 * b + u] += g * xv * yv;
                    gxe[e * U + u] += g * wv * yv;
                    reference.gy[e * L + YOFF[b] + m] += g * xv * wv;
                }
            }
        }
    }
}

void ComputeSenderReference(const HostCase& host, const std::vector<double>& gxe, ReferenceOutputs& reference)
{
    for (int64_t sender = 0; sender < N; ++sender)
    {
        for (int32_t slot = host.sndOff[sender]; slot < host.sndOff[sender + 1]; ++slot)
        {
            for (int64_t u = 0; u < U; ++u) reference.gx[sender * U + u] += gxe[host.sndE[slot] * U + u];
        }
    }
}

ReferenceOutputs ComputeReference(const HostCase& host)
{
    ReferenceOutputs reference;
    std::vector<double> gxe(E * U, 0.0);
    ComputeEdgeReference(host, gxe, reference);
    ComputeSenderReference(host, gxe, reference);
    return reference;
}

bool VerifyOutputs(const HostOutputs& actual, const ReferenceOutputs& reference)
{
    return Verify("grad_node_feats", actual.gx, reference.gx) && Verify("grad_w", actual.gw, reference.gw) &&
           Verify("grad_y", actual.gy, reference.gy);
}

bool CheckNegativeCases(DeviceCase& device, DeviceBuffers& buffers, AclContext& context)
{
    TensorHandle badInv{CreateTensor({1}, ACL_INT32, buffers.inv.ptr)};
    ExecutorHandle badExecutor;
    uint64_t badWorkspaceSize = 0;
    if (!badInv.ptr) return false;
    if (aclnnMaceSmaBwdGetWorkspaceSize(device.goT.ptr, device.xT.ptr, device.yT.ptr, device.wT.ptr, device.offT.ptr,
                                        device.ceT.ptr, device.csT.ptr, device.soT.ptr, device.seT.ptr, badInv.ptr,
                                        device.gxT.ptr, device.gwT.ptr, device.gyT.ptr, &badWorkspaceSize,
                                        &badExecutor.ptr) == ACL_SUCCESS)
        return false;
    return aclnnMaceSmaBwd(device.workspace.ptr, 1, device.executor.ptr, context.stream) != ACL_SUCCESS;
}

bool Run(AclContext& context)
{
    const HostCase host = BuildTestCase();
    DeviceBuffers buffers;
    if (!PrepareBuffers(host, buffers)) return false;
    DeviceCase device(buffers);
    if (!device.Valid() || !ExecuteValidCase(device, context)) return false;
    HostOutputs actual;
    if (!DownloadOutputs(buffers, actual)) return false;
    const ReferenceOutputs reference = ComputeReference(host);
    return VerifyOutputs(actual, reference) && CheckNegativeCases(device, buffers, context);
}

bool EmptyDenseTensorsValid(const TensorHandle& go, const TensorHandle& x, const TensorHandle& y, const TensorHandle& w)
{
    return go.ptr && x.ptr && y.ptr && w.ptr;
}

bool EmptyCsrTensorsValid(const TensorHandle& off, const TensorHandle& ce, const TensorHandle& cs,
                          const TensorHandle& so, const TensorHandle& se, const TensorHandle& inv)
{
    return off.ptr && ce.ptr && cs.ptr && so.ptr && se.ptr && inv.ptr;
}

bool EmptyOutputsValid(const TensorHandle& gx, const TensorHandle& gw, const TensorHandle& gy)
{
    return gx.ptr && gw.ptr && gy.ptr;
}

bool RunEmpty(AclContext& context)
{
    DeviceBuffer dummy, invD;
    std::vector<int32_t> inv(OD, 0), zero(1, 0);
    if (!Allocate(dummy, 64) || !Upload(invD, inv, inv.size()) ||
        aclrtMemcpy(dummy.ptr, sizeof(int32_t), zero.data(), sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        return false;
    TensorHandle go{CreateTensor({0, OD}, ACL_FLOAT, dummy.ptr)};
    TensorHandle x{CreateTensor({0, U}, ACL_FLOAT, dummy.ptr)};
    TensorHandle y{CreateTensor({0, L}, ACL_FLOAT, dummy.ptr)};
    TensorHandle w{CreateTensor({0, WS}, ACL_FLOAT, dummy.ptr)};
    TensorHandle off{CreateTensor({1}, ACL_INT32, dummy.ptr)};
    TensorHandle ce{CreateTensor({0}, ACL_INT32, dummy.ptr)};
    TensorHandle cs{CreateTensor({0}, ACL_INT32, dummy.ptr)};
    TensorHandle so{CreateTensor({1}, ACL_INT32, dummy.ptr)};
    TensorHandle se{CreateTensor({0}, ACL_INT32, dummy.ptr)};
    TensorHandle invT{CreateTensor({OD}, ACL_INT32, invD.ptr)};
    TensorHandle gx{CreateTensor({0, U}, ACL_FLOAT, dummy.ptr)};
    TensorHandle gw{CreateTensor({0, WS}, ACL_FLOAT, dummy.ptr)};
    TensorHandle gy{CreateTensor({0, L}, ACL_FLOAT, dummy.ptr)};
    if (!EmptyDenseTensorsValid(go, x, y, w) || !EmptyCsrTensorsValid(off, ce, cs, so, se, invT) ||
        !EmptyOutputsValid(gx, gw, gy))
        return false;
    uint64_t size = 1;
    ExecutorHandle executor;
    if (aclnnMaceSmaBwdGetWorkspaceSize(go.ptr, x.ptr, y.ptr, w.ptr, off.ptr, ce.ptr, cs.ptr, so.ptr, se.ptr, invT.ptr,
                                        gx.ptr, gw.ptr, gy.ptr, &size, &executor.ptr) != ACL_SUCCESS ||
        size != 0)
        return false;
    return aclnnMaceSmaBwd(nullptr, 0, executor.ptr, context.stream) == ACL_SUCCESS &&
           aclrtSynchronizeStream(context.stream) == ACL_SUCCESS;
}
}  // namespace

int main(int argc, char** argv)
{
    AclContext context;
    if (!InitAcl(context, argc > 1 ? std::atoi(argv[1]) : 0) || !Run(context) || !RunEmpty(context))
    {
        std::cerr << "MaceSmaBwd public ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MaceSmaBwd public ACLNN smoke PASSED\n";
    return 0;
}
