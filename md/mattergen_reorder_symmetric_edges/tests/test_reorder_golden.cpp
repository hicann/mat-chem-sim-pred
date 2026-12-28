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
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace
{
struct Input
{
    std::vector<int64_t> edge, neighbors;
    std::vector<float> cell, dist, vector;
};
struct Output
{
    std::vector<int64_t> edge, neighbors;
    std::vector<float> cell, dist, vector;
    int64_t count = -1;
    bool fits = false;
};
bool Earlier(const Input& in, size_t e)
{
    const float x = in.cell[3 * e], y = in.cell[3 * e + 1], z = in.cell[3 * e + 2];
    return x < 0 || (x == 0 && y < 0) || (x == 0 && y == 0 && z < 0);
}
struct ExactPlan
{
    std::vector<size_t> kept, edgeImage;
};

bool BuildExactPlan(const Input& in, ExactPlan& plan)
{
    const size_t eCount = in.dist.size(), images = in.neighbors.size();
    plan.kept.assign(images, 0);
    plan.edgeImage.assign(eCount, 0);
    size_t cursor = 0;
    for (size_t b = 0; b < images; ++b)
    {
        if (in.neighbors[b] < 0 || static_cast<uint64_t>(in.neighbors[b]) > eCount - cursor)
        {
            return false;
        }
        const size_t end = cursor + static_cast<size_t>(in.neighbors[b]);
        for (size_t e = cursor; e < end; ++e)
        {
            plan.edgeImage[e] = b;
            const int64_t s = in.edge[e], d = in.edge[eCount + e];
            plan.kept[b] += s < d || (s == d && Earlier(in, e));
        }
        cursor = end;
    }
    return cursor == eCount;
}

void InitializeExactOutput(const Input& in, const ExactPlan& plan, Output& out)
{
    out.count = static_cast<int64_t>(2 * std::accumulate(plan.kept.begin(), plan.kept.end(), size_t{0}));
    out.edge.resize(2 * out.count);
    out.cell.resize(3 * out.count);
    out.dist.resize(out.count);
    out.vector.resize(3 * out.count);
    out.neighbors.resize(in.neighbors.size());
}

void EmitEdgePair(const Input& in, Output& out, size_t e, size_t forward, size_t reverse)
{
    const size_t eCount = in.dist.size();
    const int64_t s = in.edge[e], d = in.edge[eCount + e];
    out.edge[forward] = s;
    out.edge[out.count + forward] = d;
    out.edge[reverse] = d;
    out.edge[out.count + reverse] = s;
    for (size_t a = 0; a < 3; ++a)
    {
        out.cell[3 * forward + a] = in.cell[3 * e + a];
        out.cell[3 * reverse + a] = -in.cell[3 * e + a];
        out.vector[3 * forward + a] = in.vector[3 * e + a];
        out.vector[3 * reverse + a] = -in.vector[3 * e + a];
    }
    out.dist[forward] = in.dist[e];
    out.dist[reverse] = in.dist[e];
}

void FillExactOutput(const Input& in, const ExactPlan& plan, Output& out)
{
    size_t base = 0;
    size_t cursor = 0;
    for (size_t b = 0; b < in.neighbors.size(); ++b)
    {
        const size_t end = cursor + static_cast<size_t>(in.neighbors[b]);
        size_t rank = 0;
        out.neighbors[b] = 2 * plan.kept[b];
        for (size_t e = cursor; e < end; ++e)
        {
            const int64_t s = in.edge[e], d = in.edge[in.dist.size() + e];
            if (!(s < d || (s == d && Earlier(in, e)))) continue;
            const size_t forward = base + rank, reverse = forward + plan.kept[b];
            EmitEdgePair(in, out, e, forward, reverse);
            ++rank;
        }
        base += 2 * plan.kept[b];
        cursor = end;
    }
}

Output Exact(const Input& in)
{
    Output out;
    ExactPlan plan;
    if (!BuildExactPlan(in, plan))
    {
        out.count = -1;
        return out;
    }
    InitializeExactOutput(in, plan, out);
    FillExactOutput(in, plan, out);
    out.fits = true;
    return out;
}
Output Public(const Input& in, int64_t capacity)
{
    const Output exact = Exact(in);
    Output out;
    out.count = exact.count;
    out.neighbors = exact.neighbors;
    out.edge.assign(2 * capacity, 991);
    out.cell.assign(3 * capacity, 77.0F);
    out.dist.assign(capacity, 77.0F);
    out.vector.assign(3 * capacity, 77.0F);
    if (!exact.fits || exact.count > capacity) return out;
    out.fits = true;
    std::copy(exact.edge.begin(), exact.edge.end(), out.edge.begin());
    std::copy(exact.cell.begin(), exact.cell.end(), out.cell.begin());
    std::copy(exact.dist.begin(), exact.dist.end(), out.dist.begin());
    std::copy(exact.vector.begin(), exact.vector.end(), out.vector.begin());
    return out;
}
template <typename T>
bool Bits(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}
bool Same(const Output& a, const Output& b)
{
    return a.count == b.count && a.edge == b.edge && a.neighbors == b.neighbors && Bits(a.cell, b.cell) &&
           Bits(a.dist, b.dist) && Bits(a.vector, b.vector);
}
bool ActiveSame(const Output& a, const Output& b)
{
    if (a.count != b.count || a.neighbors != b.neighbors || a.edge.size() < b.edge.size() ||
        a.cell.size() < b.cell.size() || a.dist.size() < b.dist.size() || a.vector.size() < b.vector.size())
        return false;
    return std::equal(b.edge.begin(), b.edge.end(), a.edge.begin()) &&
           (b.cell.empty() || std::memcmp(a.cell.data(), b.cell.data(), b.cell.size() * sizeof(float)) == 0) &&
           (b.dist.empty() || std::memcmp(a.dist.data(), b.dist.data(), b.dist.size() * sizeof(float)) == 0) &&
           (b.vector.empty() || std::memcmp(a.vector.data(), b.vector.data(), b.vector.size() * sizeof(float)) == 0);
}
bool Check(bool condition, const char* message)
{
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}
Input Small()
{
    Input in;
    in.edge = {0, 1, 2, 2, 3, 1, 1, 0, 2, 2, 1, 3};
    in.neighbors = {4, 2};
    in.cell = {1, 2, 3, 4, 5, 6, -1, 0, 2, 1, 0, 0, 7, 8, 9, 0, 0, -2};
    in.dist = {0.25F, 0.5F, 0.75F, 1.0F, 1.25F, 1.5F};
    in.vector.resize(18);
    for (size_t i = 0; i < in.vector.size(); ++i) in.vector[i] = static_cast<float>(i) + 0.125F;
    return in;
}

Output SmallExpected(const Input& small)
{
    Output expected;
    expected.edge = {0, 2, 1, 2, 1, 3, 1, 2, 0, 2, 3, 1};
    expected.neighbors = {4, 2};
    expected.count = 6;
    expected.fits = true;
    const int order[] = {0, 2, 0, 2, 5, 5};
    const float sign[] = {1, 1, -1, -1, 1, -1};
    for (size_t o = 0; o < 6; ++o)
    {
        expected.dist.push_back(small.dist[order[o]]);
        for (size_t a = 0; a < 3; ++a)
        {
            expected.cell.push_back(sign[o] * small.cell[3 * order[o] + a]);
            expected.vector.push_back(sign[o] * small.vector[3 * order[o] + a]);
        }
    }
    return expected;
}

bool CheckSmallCases()
{
    bool ok = true;
    const Input small = Small();
    const Output expected = SmallExpected(small);
    const Output actual = Exact(small);
    ok &= Check(Same(actual, expected), "deterministic reorder must be bit-exact");
    ok &= Check(Same(Public(small, 8), Public(small, 8)), "repeated calls must be deterministic");
    const Output shortOut = Public(small, 5);
    ok &= Check(!shortOut.fits && shortOut.count == 6 && shortOut.edge == std::vector<int64_t>(10, 991) &&
                    shortOut.cell == std::vector<float>(15, 77.0F) && shortOut.dist == std::vector<float>(5, 77.0F) &&
                    shortOut.vector == std::vector<float>(15, 77.0F),
                "capacity failure must not write edge outputs");
    Input empty;
    empty.edge.clear();
    empty.neighbors = {0};
    const Output emptyOut = Public(empty, 0);
    ok &= Check(emptyOut.fits && emptyOut.count == 0 && emptyOut.neighbors == std::vector<int64_t>{0}, "empty input");
    Input malformed = small;
    malformed.neighbors = {3, 1};
    ok &= Check(Public(malformed, 20).count == -1, "neighbors sum validation");
    return ok;
}

Input RandomInput(std::mt19937& rng, int trial)
{
    Input in;
    const size_t eCount = trial % 31, images = 1 + trial % 4;
    in.edge.resize(2 * eCount);
    in.cell.resize(3 * eCount);
    in.vector.resize(3 * eCount);
    in.dist.resize(eCount);
    for (size_t e = 0; e < eCount; ++e)
    {
        in.edge[e] = rng() % 7;
        in.edge[eCount + e] = rng() % 7;
        in.dist[e] = static_cast<float>(rng() % 1000);
        for (size_t a = 0; a < 3; ++a)
        {
            in.cell[3 * e + a] = static_cast<int>(rng() % 3) - 1;
            in.vector[3 * e + a] = static_cast<float>(static_cast<int>(rng() % 200) - 100) / 7.0F;
        }
    }
    in.neighbors.assign(images, 0);
    for (size_t e = 0; e < eCount; ++e) ++in.neighbors[rng() % images];
    return in;
}

bool CheckRandomCases()
{
    bool ok = true;
    std::mt19937 rng(7123);
    for (int trial = 0; trial < 100; ++trial)
    {
        const Input in = RandomInput(rng, trial);
        const size_t eCount = in.dist.size();
        const Output a = Public(in, 2 * eCount), b = Public(in, 2 * eCount);
        ok &= Check(a.fits && ActiveSame(a, Exact(in)) && Same(a, b), "randomized exact golden");
        if (a.count > 0) ok &= Check(!Public(in, a.count - 1).fits, "random capacity failure");
    }
    return ok;
}
}  // namespace
int main()
{
    bool ok = CheckSmallCases();
    ok &= CheckRandomCases();
    if (ok) std::cout << "MattergenReorderSymmetricEdges independent C++ golden PASSED\n";
    return ok ? 0 : 1;
}
