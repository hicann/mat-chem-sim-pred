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
#include <numeric>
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
Output Exact(const std::vector<int64_t>& value, const std::vector<int64_t>& ptr, const std::vector<int64_t>& query)
{
    Output out;
    if (ptr.empty()) return out;
    for (size_t r = 0; r < ptr.size(); ++r)
        if (ptr[r] < 0 || ptr[r] > static_cast<int64_t>(value.size()) || (r && ptr[r] < ptr[r - 1])) return out;
    for (size_t q = 0; q < query.size(); ++q)
    {
        const int64_t row = query[q];
        if (row < 0 || row + 1 >= static_cast<int64_t>(ptr.size())) return out;
        bool found = false;
        for (int64_t i = ptr[row]; i < ptr[row + 1]; ++i) found = found || value[i] == static_cast<int64_t>(q);
        if (!found) return out;
    }
    for (size_t q = 0; q < query.size(); ++q)
    {
        const int64_t row = query[q];
        int64_t ragged = 0;
        for (int64_t i = ptr[row]; i < ptr[row + 1]; ++i)
        {
            const int64_t other = value[i];
            if (other == static_cast<int64_t>(q)) continue;
            out.ba.push_back(other);
            out.ca.push_back(q);
            out.rag.push_back(ragged++);
        }
    }
    out.count = out.ba.size();
    out.fits = true;
    return out;
}
Output Public(const std::vector<int64_t>& value, const std::vector<int64_t>& ptr, const std::vector<int64_t>& query,
              int64_t capacity)
{
    const Output ref = Exact(value, ptr, query);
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
    const std::vector<int64_t> value = {2, 0, 1, 3}, ptr = {0, 3, 4}, query = {0, 0, 0, 1};
    const Output got = Exact(value, ptr, query);
    const Output expected{{2, 1, 2, 0, 0, 1}, {0, 0, 1, 1, 2, 2}, {0, 1, 0, 1, 0, 1}, 6, true};
    ok &= Check(Same(got, expected), "stored CSR order must be preserved exactly");
    ok &= Check(got.ba[0] == 2 && got.ba[1] == 1, "noncanonical row order is not normalized");
    ok &= Check(Same(Public(value, ptr, query, 8), Public(value, ptr, query, 8)), "repeated calls");
    const Output shortOut = Public(value, ptr, query, 5);
    ok &= Check(!shortOut.fits && shortOut.count == 6 && shortOut.ba == std::vector<int64_t>(5, 991) &&
                    shortOut.ca == std::vector<int64_t>(5, 991) && shortOut.rag == std::vector<int64_t>(5, 991),
                "capacity failure leaves outputs untouched");
    ok &= Check(Public({}, {0}, {}, 0).fits, "empty query");
    ok &= Check(Public({0}, {0, 2}, {0}, 2).count == -1, "rowptr beyond value storage");
    ok &= Check(Public({0}, {0, 1}, {1}, 2).count == -1, "query row range");
    ok &= Check(Public({1}, {0, 1}, {0}, 2).count == -1, "missing query self edge");
    std::mt19937 rng(9191);
    for (int trial = 0; trial < 150; ++trial)
    {
        const size_t qCount = trial % 33, rows = 1 + trial % 5;
        std::vector<int64_t> values(qCount), qry(qCount), rowOf(qCount), counts(rows, 0);
        std::iota(values.begin(), values.end(), 0);
        std::shuffle(values.begin(), values.end(), rng);
        for (size_t q = 0; q < qCount; ++q)
        {
            rowOf[q] = rng() % rows;
            ++counts[rowOf[q]];
        }
        std::vector<int64_t> offsets(rows + 1, 0);
        for (size_t r = 0; r < rows; ++r) offsets[r + 1] = offsets[r] + counts[r];
        std::vector<int64_t> shuffled(qCount), fill = offsets;
        for (size_t q = 0; q < qCount; ++q) shuffled[fill[rowOf[q]]++] = values[q];
        for (size_t q = 0; q < qCount; ++q) qry[values[q]] = rowOf[q];
        const Output a = Public(shuffled, offsets, qry, qCount * (qCount > 0 ? qCount - 1 : 0));
        const Output b = Public(shuffled, offsets, qry, qCount * (qCount > 0 ? qCount - 1 : 0));
        ok &= Check(a.fits && ActiveSame(a, Exact(shuffled, offsets, qry)) && Same(a, b), "random exact-order golden");
        if (a.count > 0) ok &= Check(!Public(shuffled, offsets, qry, a.count - 1).fits, "random capacity failure");
    }
    if (ok) std::cout << "MattergenSortedCsrTripletEnumerate independent C++ golden PASSED\n";
    return ok ? 0 : 1;
}
