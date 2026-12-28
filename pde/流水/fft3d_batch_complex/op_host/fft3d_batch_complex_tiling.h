/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT3D_BATCH_COMPLEX_TILING_H_
#define FFT3D_BATCH_COMPLEX_TILING_H_

#include <cmath>
#include <cstdint>
#include <limits>

struct Fft3dBatchComplexTiling
{
    uint32_t kind;
    uint32_t ctl;
    int32_t b32;
    int32_t lid;
    int64_t b;
    int64_t nx;
    int64_t ny;
    int64_t nz;
    float sc;
};

namespace fft3d_host_plan
{
constexpr uint32_t kLine4 = 1U;
constexpr uint32_t kGrid2x2 = 2U;
constexpr uint32_t kVol4S = 3U;
constexpr uint32_t kVol4B = 4U;
constexpr uint32_t kVol8S = 5U;
constexpr uint32_t kVol8B = 6U;
constexpr uint32_t kPl8S = 7U;
constexpr uint32_t kPl8B = 8U;
constexpr uint32_t kR46 = 9U;
constexpr uint32_t kPfa1 = 10U;
constexpr uint32_t kPfa2 = 11U;
constexpr uint32_t kMicro = 12U;
constexpr uint32_t kC64 = 13U;
constexpr uint32_t kS48 = 14U;
constexpr uint32_t kGen = 15U;

constexpr uint64_t kTilingKeyMix11 = 1ULL;
constexpr uint64_t kTilingKeyMix12 = 2ULL;

inline int64_t DieAic(int64_t c)
{
    if (c <= 0 || c >= 20)
    {
        return 10;
    }
    return (c > 10) ? 10 : c;
}

inline uint32_t GridFit(int64_t w, int64_t cap)
{
    const int64_t g = (w < cap) ? w : cap;
    return static_cast<uint32_t>(g > 0 ? g : 1);
}

inline bool PfaOk(int64_t n)
{
    return n > 15 && (n % 15) == 0 && (n / 15) == 9;
}

inline bool LeftOk(int64_t n)
{
    return n >= 48 && n <= 64 && ((n & 15) == 0);
}

inline bool RightOk(int64_t n)
{
    return n >= 64 && n <= 80 && ((n & 15) == 0);
}

inline float NormK(int64_t nx, int64_t ny, int64_t nz, uint32_t m, bool inv, int64_t normMode)
{
    double p = 1.0;
    if ((m & 1U) != 0U) p *= static_cast<double>(nx);
    if ((m & 2U) != 0U) p *= static_cast<double>(ny);
    if ((m & 4U) != 0U) p *= static_cast<double>(nz);
    if (normMode == 2) return static_cast<float>(1.0 / std::sqrt(p));
    if (normMode == 1) return inv ? 1.0F : static_cast<float>(1.0 / p);
    return inv ? static_cast<float>(1.0 / p) : 1.0F;
}

inline bool CheckMulOverflow(int64_t a, int64_t b)
{
    if (b == 0 || b < 0)
    {
        return true;
    }
    int64_t prod = 0;
    return __builtin_mul_overflow(a, b, &prod);
}

inline bool ValidatePlanArgs(int64_t b, int64_t nx, int64_t ny, int64_t nz,
                             int64_t normMode, int64_t axesMask, int64_t availCores)
{
    if (b <= 0 || nx <= 0 || ny <= 0 || nz <= 0)
    {
        return false;
    }
    if (normMode < 0 || normMode > 2 || axesMask < 0 || axesMask > 7 || availCores <= 0)
    {
        return false;
    }
    if (CheckMulOverflow(b, nx) || CheckMulOverflow(b * nx, ny) || CheckMulOverflow(b * nx * ny, nz))
    {
        return false;
    }
    return true;
}

inline uint32_t EffectiveMask(int64_t nx, int64_t ny, int64_t nz, int64_t axesMask)
{
    uint32_t m = 0U;
    if ((axesMask & 1) != 0 && nx > 1) m |= 1U;
    if ((axesMask & 2) != 0 && ny > 1) m |= 2U;
    if ((axesMask & 4) != 0 && nz > 1) m |= 4U;
    return m;
}

inline bool TryPlanMicro(uint32_t m, bool inverse, float sc,
                         Fft3dBatchComplexTiling& t, uint32_t& blockDim, uint64_t& tilingKey)
{
    const int64_t vol = t.nx * t.ny * t.nz;
    if (t.b != 1 || vol > 4)
    {
        return false;
    }
    tilingKey = kTilingKeyMix11;
    blockDim = 1U;
    if (vol == 2)
    {
        t.kind = kMicro;
        t.lid = 2;
        return true;
    }
    const int32_t nd = static_cast<int32_t>((t.nx > 1) + (t.ny > 1) + (t.nz > 1));
    if (vol == 4 && nd < 2)
    {
        t.kind = (!inverse && sc == 1.0F) ? kLine4 : kMicro;
        t.lid = 0;
        return true;
    }
    if (vol != 4)
    {
        return false;
    }
    uint32_t m2 = 0U;
    uint32_t bit = 1U;
    if (t.nx > 1) { if ((m & 1U) != 0U) m2 |= bit; bit <<= 1; }
    if (t.ny > 1) { if ((m & 2U) != 0U) m2 |= bit; bit <<= 1; }
    if (t.nz > 1) { if ((m & 4U) != 0U) m2 |= bit; }
    if (m2 >= 3U && !inverse && sc == 1.0F)
    {
        t.kind = kGrid2x2;
        return true;
    }
    t.kind = kMicro;
    t.lid = 1;
    t.ctl = m2 | (inverse ? 8U : 0U) | ((sc != 1.0F) ? 16U : 0U);
    return true;
}

inline bool TryPlanSmallCube(uint32_t m, int64_t aic,
                             Fft3dBatchComplexTiling& t, uint32_t& blockDim, uint64_t& tilingKey)
{
    if (m != 7U || t.nx != t.ny || t.ny != t.nz)
    {
        return false;
    }
    if (t.nx == 8)
    {
        tilingKey = kTilingKeyMix11;
        t.kind = (t.b == 1) ? kVol8S : kVol8B;
        blockDim = (t.b == 1) ? 1U : GridFit(t.b, aic);
        return true;
    }
    if (t.nx == 4)
    {
        tilingKey = kTilingKeyMix11;
        t.kind = (t.b == 1) ? kVol4S : kVol4B;
        const int64_t work = ((t.b & 1) == 0) ? (t.b >> 1) : t.b;
        blockDim = (t.b == 1) ? 1U : GridFit(work, aic);
        return true;
    }
    return false;
}

inline bool TryPlanPlaneRect(uint32_t m, int64_t aic,
                             Fft3dBatchComplexTiling& t, uint32_t& blockDim, uint64_t& tilingKey)
{
    if (t.nx < 2 && t.ny == 8 && t.nz == 8)
    {
        tilingKey = kTilingKeyMix11;
        t.kind = (t.b == 1) ? kPl8S : kPl8B;
        blockDim = (t.b == 1) ? 1U : GridFit(t.b, aic);
        return true;
    }
    const bool isR46 = ((m & 4U) == 0U) && (t.nx * t.ny == 24) && (t.nx < t.ny);
    if (isR46 && ((t.nx & 3) == 0) && (t.nz == 8))
    {
        tilingKey = kTilingKeyMix11;
        t.kind = kR46;
        blockDim = GridFit(t.b, aic);
        return true;
    }
    return false;
}

inline bool TryPlanPfa(uint32_t m, int64_t aic,
                       Fft3dBatchComplexTiling& t, uint32_t& blockDim, uint64_t& tilingKey)
{
    const bool px = (m == 1U && t.ny < 2 && t.nz < 2 && PfaOk(t.nx));
    const bool py = (m == 2U && t.nz < 2 && PfaOk(t.ny));
    const bool pz = (m == 4U && PfaOk(t.nz));
    if (!px && !py && !pz)
    {
        return false;
    }
    tilingKey = kTilingKeyMix11;
    const int64_t lines = px ? t.b : (py ? (t.b * t.nx) : (t.b * t.nx * t.ny));
    if ((lines & 1) == 0 && lines >= 2)
    {
        const int64_t pairs = lines >> 1;
        t.kind = kPfa2;
        t.b32 = static_cast<int32_t>(pairs);
        blockDim = GridFit(pairs, aic);
        return true;
    }
    t.kind = kPfa1;
    t.b32 = static_cast<int32_t>(lines);
    blockDim = GridFit(lines, aic);
    return true;
}

inline bool TryPlanLargeCube(uint32_t m, bool inverse, int64_t aic,
                             Fft3dBatchComplexTiling& t, uint32_t& blockDim, uint64_t& tilingKey)
{
    if (m != 7U || inverse || !LeftOk(t.nx) || !LeftOk(t.ny) || !RightOk(t.nz))
    {
        return false;
    }
    const bool eqCube = (t.nx == t.ny) && (t.ny == t.nz);
    if (aic >= 2 && eqCube)
    {
        tilingKey = kTilingKeyMix12;
        t.kind = kC64;
        blockDim = static_cast<uint32_t>(aic);
        return true;
    }
    if (t.nx < t.ny && t.nz > t.ny)
    {
        tilingKey = kTilingKeyMix12;
        t.kind = kS48;
        blockDim = static_cast<uint32_t>(aic);
        return true;
    }
    return false;
}

inline bool BuildPlan(int64_t b, int64_t nx, int64_t ny, int64_t nz,
                      bool inverse, int64_t normMode, int64_t axesMask, int64_t availCores,
                      Fft3dBatchComplexTiling& t, uint32_t& blockDim, uint64_t& tilingKey)
{
    if (!ValidatePlanArgs(b, nx, ny, nz, normMode, axesMask, availCores))
    {
        return false;
    }
    const uint32_t m = EffectiveMask(nx, ny, nz, axesMask);
    const int64_t aic = DieAic(availCores);
    const float sc = NormK(nx, ny, nz, m, inverse, normMode);

    t = Fft3dBatchComplexTiling{};
    t.ctl = m | (inverse ? 8U : 0U) | ((sc != 1.0F) ? 16U : 0U);
    t.b32 = static_cast<int32_t>(b);
    t.b = b;
    t.nx = nx;
    t.ny = ny;
    t.nz = nz;
    t.sc = sc;

    if (m != 0U && TryPlanMicro(m, inverse, sc, t, blockDim, tilingKey)) return true;
    if (m != 0U && TryPlanSmallCube(m, aic, t, blockDim, tilingKey)) return true;
    if (m != 0U && TryPlanPlaneRect(m, aic, t, blockDim, tilingKey)) return true;
    if (m != 0U && TryPlanPfa(m, aic, t, blockDim, tilingKey)) return true;
    if (m != 0U && TryPlanLargeCube(m, inverse, aic, t, blockDim, tilingKey)) return true;

    tilingKey = kTilingKeyMix12;
    t.kind = kGen;
    blockDim = static_cast<uint32_t>(aic);
    return true;
}

}  // namespace fft3d_host_plan

#endif  // FFT3D_BATCH_COMPLEX_TILING_H_
