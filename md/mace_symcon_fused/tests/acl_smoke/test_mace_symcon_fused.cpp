/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Minimal ACL smoke for MaceSymconFused: a few rows sorted by element, checked against the degree-3
// polynomial evaluated on the host. The coefficients are random; reference/reference.py builds real ones.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "mace_symcon_fused_host.h"

namespace
{
constexpr uint32_t C = 128;
constexpr uint32_t ELL = 16;
constexpr uint32_t TILE = 8;
constexpr uint32_t MT = 968;

void Check(aclError value, const char* name)
{
    if (value != ACL_SUCCESS)
    {
        std::fprintf(stderr, "%s failed (%d)\n", name, static_cast<int>(value));
        std::exit(1);
    }
}

void CopyIn(void** device, const void* host, size_t bytes)
{
    Check(aclrtMalloc(device, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc");
    Check(aclrtMemcpy(*device, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy in");
}

float Sample(uint32_t index) { return static_cast<float>(std::sin(0.37 * static_cast<double>(index) + 1.3)); }

struct Case
{
    uint32_t numRows = 0U;
    uint32_t nElem = 0U;
    uint32_t dOut = 0U;
    std::vector<int32_t> eoff;
    std::vector<float> xt, a, gradOut;
};

void Fill(std::vector<float>& values, uint32_t offset)
{
    for (size_t i = 0U; i < values.size(); ++i)
    {
        values[i] = Sample(static_cast<uint32_t>(i) + offset);
    }
}

Case MakeCase(const std::vector<int32_t>& eoff, uint32_t dOut)
{
    Case c;
    c.eoff = eoff;
    c.nElem = static_cast<uint32_t>(eoff.size() - 1U);
    c.numRows = static_cast<uint32_t>(eoff.back());
    c.dOut = dOut;
    c.xt.resize(ELL * c.numRows * C);
    c.a.resize(static_cast<size_t>(c.nElem) * dOut * MT * TILE * C);
    c.gradOut.resize(c.numRows * dOut * C);
    Fill(c.xt, 0U);
    Fill(c.a, 5000U);
    Fill(c.gradOut, 9000U);
    return c;
}

struct Buffers
{
    void* device[6] = {};  // xt, eoff, a, out, gradOut, gradXt
    void* workspace = nullptr;
    uint64_t workspaceBytes = 0U;
};

void Upload(const Case& c, Buffers& b)
{
    const size_t floats = sizeof(float);
    CopyIn(&b.device[0], c.xt.data(), c.xt.size() * floats);
    CopyIn(&b.device[1], c.eoff.data(), c.eoff.size() * sizeof(int32_t));
    CopyIn(&b.device[2], c.a.data(), c.a.size() * floats);
    CopyIn(&b.device[4], c.gradOut.data(), c.gradOut.size() * floats);
    Check(aclrtMalloc(&b.device[3], c.numRows * c.dOut * C * floats, ACL_MEM_MALLOC_HUGE_FIRST), "out");
    Check(aclrtMalloc(&b.device[5], c.xt.size() * floats, ACL_MEM_MALLOC_HUGE_FIRST), "gradXt");
    b.workspaceBytes = aclnnMaceSymconFusedForwardGetWorkspaceSize(c.numRows, c.nElem, c.dOut);
    Check(aclrtMalloc(&b.workspace, b.workspaceBytes, ACL_MEM_MALLOC_HUGE_FIRST), "workspace");
}

struct Outputs
{
    std::vector<float> out, gradXt;
};

void Download(void* device, std::vector<float>& host)
{
    const size_t bytes = host.size() * sizeof(float);
    Check(aclrtMemcpy(host.data(), bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy out");
}

// Launches forward and backward, including two calls that must be rejected; returns the failures.
size_t Launch(const Case& c, const Buffers& b, aclrtStream stream)
{
    const auto forward = [&](uint64_t workspaceSize, void* xtPointer)
    {
        return aclnnMaceSymconFusedForward(xtPointer, b.device[1], b.device[2], b.device[3], c.numRows, c.nElem, c.dOut,
                                           b.workspace, workspaceSize, stream);
    };
    size_t failures = 0U;
    if (forward(0U, b.device[0]) != ACL_ERROR_INVALID_PARAM ||
        forward(b.workspaceBytes, nullptr) != ACL_ERROR_INVALID_PARAM)
    {
        std::fprintf(stderr, "forward did not reject invalid parameters\n");
        ++failures;
    }
    if (forward(b.workspaceBytes, b.device[0]) != ACL_SUCCESS)
    {
        std::fprintf(stderr, "forward launch failed\n");
        ++failures;
    }
    if (aclnnMaceSymconFusedBackward(b.device[0], b.device[4], b.device[1], b.device[2], b.device[5], c.numRows,
                                     c.nElem, c.dOut, b.workspace, b.workspaceBytes, stream) != ACL_SUCCESS)
    {
        std::fprintf(stderr, "backward launch failed\n");
        ++failures;
    }
    Check(aclrtSynchronizeStream(stream), "sync");
    return failures;
}

struct Wanted
{
    std::vector<double> out, gradXt;
};

uint32_t ElementOf(const Case& c, uint32_t row)
{
    for (uint32_t e = 0U; e < c.nElem; ++e)
    {
        if (row < static_cast<uint32_t>(c.eoff[e + 1U]))
        {
            return e;
        }
    }
    return c.nElem - 1U;
}

// One channel of one row and one output component.
struct Channel
{
    const float* coeff;  // coefficients of this (element, w, slot, channel), one per monomial
    size_t step;         // distance between two monomials
    size_t gradStride;   // distance between two components in grad_xt
    double x[ELL];
    double g;
    double* out;
    double* grad;
};

Channel MakeChannel(const Case& c, uint32_t row, uint32_t w, uint32_t chan, double* out, double* grad)
{
    const uint32_t e = ElementOf(c, row);
    // tiles start at the element's first row, so the slot of a row is its offset from that row
    const size_t slot = (row - static_cast<uint32_t>(c.eoff[e])) % TILE;
    const size_t base = (static_cast<size_t>(e) * c.dOut + w) * MT * TILE * C + slot * C + chan;
    Channel ch;
    ch.coeff = c.a.data() + base;
    ch.step = static_cast<size_t>(TILE) * C;             // A is (nElem, dOut, MT, TILE, C)
    ch.gradStride = static_cast<size_t>(c.numRows) * C;  // grad_xt is (16, rows, 128)
    for (uint32_t i = 0U; i < ELL; ++i)
    {
        ch.x[i] = c.xt[static_cast<size_t>(i) * c.numRows * C + static_cast<size_t>(row) * C + chan];
    }
    ch.g = c.gradOut[(static_cast<size_t>(row) * c.dOut + w) * C + chan];
    ch.out = out;
    ch.grad = grad;
    return ch;
}

double Coefficient(const Channel& ch, size_t t) { return ch.coeff[t * ch.step]; }

// The monomial index t runs over the singles, then the pairs (a <= b), then the triples
// (a <= b <= c), the order of the coefficient tensor.
void AccumulateSingles(const Channel& ch)
{
    for (uint32_t a = 0U; a < ELL; ++a)
    {
        const double ca = Coefficient(ch, a);
        *ch.out += ca * ch.x[a];
        ch.grad[a * ch.gradStride] += ch.g * ca;
    }
}

void AccumulatePairs(const Channel& ch)
{
    size_t t = 16U;
    for (uint32_t a = 0U; a < ELL; ++a)
    {
        for (uint32_t b = a; b < ELL; ++b)
        {
            const double cb = Coefficient(ch, t++);
            *ch.out += cb * ch.x[a] * ch.x[b];
            ch.grad[a * ch.gradStride] += ch.g * cb * ch.x[b];
            ch.grad[b * ch.gradStride] += ch.g * cb * ch.x[a];
        }
    }
}

void AccumulateTriples(const Channel& ch)
{
    size_t t = 16U + 136U;
    for (uint32_t a = 0U; a < ELL; ++a)
    {
        for (uint32_t b = a; b < ELL; ++b)
        {
            for (uint32_t k = b; k < ELL; ++k)
            {
                const double ck = Coefficient(ch, t++);
                *ch.out += ck * ch.x[a] * ch.x[b] * ch.x[k];
                ch.grad[a * ch.gradStride] += ch.g * ck * ch.x[b] * ch.x[k];
                ch.grad[b * ch.gradStride] += ch.g * ck * ch.x[a] * ch.x[k];
                ch.grad[k * ch.gradStride] += ch.g * ck * ch.x[a] * ch.x[b];
            }
        }
    }
}

Wanted Expected(const Case& c)
{
    Wanted wanted;
    wanted.out.assign(c.numRows * c.dOut * C, 0.0);
    wanted.gradXt.assign(c.xt.size(), 0.0);
    for (uint32_t row = 0U; row < c.numRows; ++row)
    {
        for (uint32_t w = 0U; w < c.dOut; ++w)
        {
            for (uint32_t chan = 0U; chan < C; ++chan)
            {
                double* out = &wanted.out[(static_cast<size_t>(row) * c.dOut + w) * C + chan];
                double* grad = &wanted.gradXt[static_cast<size_t>(row) * C + chan];
                const Channel ch = MakeChannel(c, row, w, chan, out, grad);
                AccumulateSingles(ch);
                AccumulatePairs(ch);
                AccumulateTriples(ch);
            }
        }
    }
    return wanted;
}

struct Errors
{
    size_t mismatches = 0U;
    double out = 0.0;
    double gradXt = 0.0;
};

// NaN never passes the comparison, so nan_count stays inside mismatches.
void Compare(const std::vector<float>& got, const std::vector<double>& want, Errors& errors, double Errors::*maxErr)
{
    for (size_t i = 0U; i < got.size(); ++i)
    {
        const double err = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (!(err <= 1e-4 * (1.0 + std::fabs(want[i]))))
        {
            ++errors.mismatches;
        }
        if (err > errors.*maxErr)
        {
            errors.*maxErr = err;
        }
    }
}

void Release(Buffers& b)
{
    aclrtFree(b.workspace);
    for (void* pointer : b.device)
    {
        aclrtFree(pointer);
    }
}

// Returns the number of failures.
size_t RunCase(aclrtStream stream, const std::vector<int32_t>& eoff, uint32_t dOut)
{
    const Case c = MakeCase(eoff, dOut);
    Buffers buffers;
    Upload(c, buffers);
    size_t failures = Launch(c, buffers, stream);
    Outputs got;
    got.out.resize(c.numRows * dOut * C);
    got.gradXt.resize(c.xt.size());
    Download(buffers.device[3], got.out);
    Download(buffers.device[5], got.gradXt);
    const Wanted wanted = Expected(c);
    Errors errors;
    Compare(got.out, wanted.out, errors, &Errors::out);
    Compare(got.gradXt, wanted.gradXt, errors, &Errors::gradXt);
    failures += errors.mismatches;
    Release(buffers);
    std::printf("numRows=%u nElem=%u dOut=%u: mismatches=%zu max_abs_err out=%.3e grad_xt=%.3e: %s\n", c.numRows,
                c.nElem, dOut, errors.mismatches, errors.out, errors.gradXt, failures == 0U ? "PASS" : "FAIL");
    return failures;
}
}  // namespace

int main(int argc, char** argv)
{
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    Check(aclInit(nullptr), "init");
    Check(aclrtSetDevice(device), "device");
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream), "stream");
    size_t failures = RunCase(stream, {0, 8}, 1U);  // one full tile
    failures += RunCase(stream, {0, 3, 5}, 3U);     // two elements, partial tiles
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return failures == 0U ? 0 : 10;
}
