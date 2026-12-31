/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
namespace
{
struct Output
{
    std::vector<int64_t> ba, ca, rag;
    int64_t count = -1;
    bool fits = false;
};
Output Exact(const std::vector<int64_t>& edge, int64_t atoms)
{
    Output out;
    const size_t e = edge.size() / 2;
    std::vector<int64_t> degree(atoms, 0), start(atoms + 1, 0), fill(atoms, 0), csr(e), target(e);
    for (size_t i = 0; i < e; ++i)
    {
        if (edge[i] < 0 || edge[i] >= atoms || edge[e + i] < 0 || edge[e + i] >= atoms) return out;
        target[i] = edge[e + i];
        ++degree[target[i]];
    }
    for (int64_t a = 0; a < atoms; ++a) start[a + 1] = start[a] + degree[a];
    for (size_t i = 0; i < e; ++i) csr[start[target[i]] + fill[target[i]]++] = i;
    for (size_t i = 0; i < e; ++i)
    {
        int64_t ragged = 0;
        for (int64_t j = start[target[i]]; j < start[target[i] + 1]; ++j)
        {
            if (csr[j] == static_cast<int64_t>(i)) continue;
            out.ba.push_back(csr[j]);
            out.ca.push_back(i);
            out.rag.push_back(ragged++);
        }
    }
    out.count = out.ba.size();
    out.fits = true;
    return out;
}
Output Public(const std::vector<int64_t>& edge, int64_t atoms, int64_t capacity)
{
    const Output ref = Exact(edge, atoms);
    Output out;
    out.count = ref.count;
    out.ba.assign(capacity, 991);
    out.ca.assign(capacity, 991);
    out.rag.assign(capacity, 991);
    if (!ref.fits || ref.count > capacity) return out;
    out.fits = true;
    std::copy(ref.ba.begin(), ref.ba.end(), out.ba.begin());
    std::copy(ref.ca.begin(), ref.ca.end(), out.ca.begin());
    std::copy(ref.rag.begin(), ref.rag.end(), out.rag.begin());
    return out;
}
bool Same(const Output& a, const Output& b)
{
    return a.count == b.count && a.ba == b.ba && a.ca == b.ca && a.rag == b.rag;
}
bool ActiveSame(const Output& a, const Output& b)
{
    return a.count == b.count && a.ba.size() >= b.ba.size() && a.ca.size() >= b.ca.size() &&
           a.rag.size() >= b.rag.size() && std::equal(b.ba.begin(), b.ba.end(), a.ba.begin()) &&
           std::equal(b.ca.begin(), b.ca.end(), a.ca.begin()) && std::equal(b.rag.begin(), b.rag.end(), a.rag.begin());
}
bool Check(bool ok, const char* message)
{
    if (!ok) std::cerr << "FAIL: " << message << '\n';
    return ok;
}
}  // namespace
int main()
{
    bool ok = true;
    const std::vector<int64_t> edge = {0, 1, 0, 1, 0, 0, 0, 1};
    const Output got = Exact(edge, 2);
    const Output expected{{1, 2, 0, 2, 0, 1}, {0, 0, 1, 1, 2, 2}, {0, 1, 0, 1, 0, 1}, 6, true};
    ok &= Check(Same(got, expected), "deterministic stable original-edge order");
    ok &= Check(got.ba[0] == 1 && got.ba[1] == 2, "group zero preserves input edge order 1,2");
    ok &= Check(Same(Public(edge, 2, 8), Public(edge, 2, 8)), "repeated calls");
    const Output shortOut = Public(edge, 2, 5);
    ok &= Check(!shortOut.fits && shortOut.count == 6 && shortOut.ba == std::vector<int64_t>(5, 991) &&
                    shortOut.ca == std::vector<int64_t>(5, 991) && shortOut.rag == std::vector<int64_t>(5, 991),
                "capacity failure leaves outputs untouched");
    ok &= Check(Public({}, 1, 0).fits && Public({}, 1, 0).count == 0, "empty edge list");
    ok &= Check(Public({0, 2}, 2, 4).count == -1, "out-of-range target");
    ok &= Check(Public({-1, 0}, 2, 4).count == -1, "out-of-range source");
    std::mt19937 rng(8181);
    for (int trial = 0; trial < 150; ++trial)
    {
        const int64_t atoms = 1 + trial % 9;
        const size_t e = trial % 37;
        std::vector<int64_t> input(2 * e);
        for (size_t i = 0; i < e; ++i)
        {
            input[i] = rng() % atoms;
            input[e + i] = rng() % atoms;
        }
        const Output a = Public(input, atoms, e * (e > 0 ? e - 1 : 0)),
                     b = Public(input, atoms, e * (e > 0 ? e - 1 : 0));
        ok &= Check(a.fits && ActiveSame(a, Exact(input, atoms)) && Same(a, b), "random stable CSR golden");
        if (a.count > 0) ok &= Check(!Public(input, atoms, a.count - 1).fits, "random capacity failure");
    }
    if (ok) std::cout << "MattergenGetTriplets independent C++ golden PASSED\n";
    return ok ? 0 : 1;
}
