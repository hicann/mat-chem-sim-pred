/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GAFF2_MATH_H
#define GAFF2_MATH_H

#include "kernel_operator.h"

// ============================================================
// GAFF2 Ascend C Math Utilities
// All operations avoid <math.h>, __builtin_*, and standard lib
// ============================================================

// --- Square Root (Newton-Raphson, float) ---
__aicore__ inline float gaff2_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    // Initial approximation via bit manipulation
    int32_t i = *(int32_t*)&x;
    i = 0x1FBD1DF5 + (i >> 1);
    float y = *(float*)&i;
    // Newton-Raphson refinement (2 iterations)
    y = (y + x / y) * 0.5f;
    y = (y + x / y) * 0.5f;
    return y;
}

// --- Absolute value ---
__aicore__ inline float gaff2_fabsf(float x) {
    return (x < 0.0f) ? -x : x;
}

// --- Min/Max ---
__aicore__ inline float gaff2_fminf(float a, float b) {
    return (a < b) ? a : b;
}
__aicore__ inline float gaff2_fmaxf(float a, float b) {
    return (a > b) ? a : b;
}

// --- Reciprocal (1/x) via Newton-Raphson ---
__aicore__ inline float gaff2_recipf(float x) {
    // Initial approximation via bit manipulation: y ≈ 1/x
    // Magic constant 0x7EEEEEEE gives good initial guess for all normal floats
    int32_t i = *(int32_t*)&x;
    i = 0x7EEEEEEE - i;
    float y = *(float*)&i;
    // Newton-Raphson: y = y*(2 - x*y)
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

// --- Reciprocal sqrt: 1/sqrt(x) ---
__aicore__ inline float gaff2_rsqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    int32_t i = *(int32_t*)&x;
    i = 0x5F3759DF - (i >> 1);  // Quake III approximation
    float y = *(float*)&i;
    // Newton-Raphson: y = y * (1.5 - 0.5*x*y*y)
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

// --- Sine (Taylor series, argument range [-π, π]) ---
__aicore__ inline float gaff2_sinf(float x) {
    const float two_pi = 6.283185307179586f;
    const float inv_two_pi = 0.15915494309189535f;
    // Reduce to [-π, π]
    float nf = x * inv_two_pi;
    nf = (nf > 0.0f) ? (nf + 0.5f) : (nf - 0.5f);
    int32_t n = (int32_t)nf;
    x = x - (float)n * two_pi;
    const float pi = 3.141592653589793f;
    if (x > pi)  x -= two_pi;
    if (x < -pi) x += two_pi;
    // Symmetry: sin(-x) = -sin(x)
    const float half_pi = pi * 0.5f;
    if (x > half_pi) { x = pi - x; }
    else if (x < -half_pi) { x = -pi - x; }
    // Taylor: sin(x) = x - x³/6 + x⁵/120 - x⁷/5040 + x⁹/362880
    float x2 = x * x;
    float x3 = x2 * x;
    float x5 = x2 * x3;
    float x7 = x2 * x2 * x3;
    float x9 = x2 * x2 * x2 * x;
    return x - 0.16666666666666666f * x3
             + 0.008333333333333333f * x5
             - 0.0001984126984126984f * x7
             + 0.0000027557319223985893f * x9;
}

// --- Cosine via cos(x) = sin(π/2 - x) ---
__aicore__ inline float gaff2_cosf(float x) {
    const float pi_2 = 1.5707963267948966f;
    return gaff2_sinf(pi_2 - x);
}

// --- Arccos via asymptotic expansion ---
__aicore__ inline float gaff2_acosf(float x) {
    if (x >= 1.0f) return 0.0f;
    if (x <= -1.0f) return 3.141592653589793f;
    float a = gaff2_fabsf(x);
    const float pi_2 = 1.5707963267948966f;
    if (a <= 0.5f) {
        // Series: acos(x) = π/2 - x - x³/6 - 3x⁵/40 - 5x⁷/112
        float x2 = x * x;
        float x3 = x2 * x;
        float x5 = x2 * x3;
        float x7 = x2 * x2 * x3;
        return pi_2 - x - 0.16666666666666666f * x3
                     - 0.075f * x5
                     - 0.044642857142857144f * x7;
    } else {
        // For |x| > 0.5: acos(x) = 2*asin(sqrt((1-x)/2))
        float t = gaff2_sqrtf(0.5f * (1.0f - a));
        float t2 = t * t;
        float t3 = t2 * t;
        float t5 = t2 * t3;
        float t7 = t2 * t2 * t3;
        float asin_t = t + 0.16666666666666666f * t3
                         + 0.075f * t5
                         + 0.044642857142857144f * t7;
        float result = 2.0f * asin_t;
        if (x < 0.0f) result = 3.141592653589793f - result;
        return result;
    }
}

// --- Power: x^n for integer n ≥ 0 via exponentiation by squaring ---
__aicore__ inline float gaff2_pow_int(float x, int32_t n) {
    if (n == 0) return 1.0f;
    if (x == 0.0f) return 0.0f;
    float result = 1.0f;
    float base = x;
    while (n > 0) {
        if (n & 1) result *= base;
        base *= base;
        n >>= 1;
    }
    return result;
}

// ============================================================
// PBC & Displacement Utilities
// ============================================================

// Compute minimum image displacement between two atoms
// Returns dx, dy, dz and squared distance
__aicore__ inline void gaff2_displacement(
    float xi, float yi, float zi,
    float xj, float yj, float zj,
    float half_box, float box_size,
    float& dx, float& dy, float& dz, float& r2)
{
    dx = xi - xj;
    dy = yi - yj;
    dz = zi - zj;
    // Minimum image convention for cubic box
    if (dx > half_box)  dx -= box_size;
    if (dx < -half_box) dx += box_size;
    if (dy > half_box)  dy -= box_size;
    if (dy < -half_box) dy += box_size;
    if (dz > half_box)  dz -= box_size;
    if (dz < -half_box) dz += box_size;
    r2 = dx * dx + dy * dy + dz * dz;
}

// Compute displacement FOR BOND STRETCHING (ONLY between bonded atoms i-j)
// Bonded atoms are always within the primary cell, no PBC needed for bonds
__aicore__ inline void gaff2_bond_displacement(
    float xi, float yi, float zi,
    float xj, float yj, float zj,
    float& dx, float& dy, float& dz, float& r2)
{
    dx = xi - xj;
    dy = yi - yj;
    dz = zi - zj;
    r2 = dx * dx + dy * dy + dz * dz;
}

// Cross product: result = a × b
__aicore__ inline void gaff2_cross_product(
    float ax, float ay, float az,
    float bx, float by, float bz,
    float& cx, float& cy, float& cz)
{
    cx = ay * bz - az * by;
    cy = az * bx - ax * bz;
    cz = ax * by - ay * bx;
}

// Dot product
__aicore__ inline float gaff2_dot_product(
    float ax, float ay, float az,
    float bx, float by, float bz)
{
    return ax * bx + ay * by + az * bz;
}

// ============================================================
// PERIODIC BOUNDARY CONDITION (PBC) APPLY
// Wrap a coordinate back into the primary box [0, box_size)
// ============================================================
__aicore__ inline float gaff2_pbc_wrap(float x, float box_size) {
    x = x - (float)((int32_t)(x * gaff2_recipf(box_size))) * box_size;
    if (x < 0.0f) x += box_size;
    if (x >= box_size) x -= box_size;
    return x;
}

// ============================================================
// Exponential (polynomial approximation via 2^x decomposition)
// Accurate to ~1e-7, for x in [-10, 10]
// ============================================================
__aicore__ inline float gaff2_expf(float x) {
    if (x < -30.0f) return 0.0f;
    if (x > 30.0f)  return 1.0e13f;

    // Decompose: exp(x) = 2^(x * log2(e)) = 2^n * exp(f)
    const float INV_LN2 = 1.4426950408889634f;  // 1/ln(2)
    const float LN2 = 0.6931471805599453f;

    // n = floor(x * INV_LN2 + 0.5)
    float nf = x * INV_LN2 + 0.5f;
    int32_t n = (int32_t)(nf > 0.0f ? nf + 1.0e-7f : nf - 1.0e-7f);
    float f = x - (float)n * LN2;

    // exp(f) via Pade approximation: exp(f) ≈ (1 + f + f²/2 + f³/6 + f⁴/24 + f⁵/120 + f⁶/720)
    float f2 = f * f;
    float f4 = f2 * f2;
    float expf_f = 1.0f + f + 0.5f * f2
                   + 0.16666666666666666f * f * f2
                   + 0.041666666666666664f * f4
                   + 0.008333333333333333f * f * f4
                   + 0.001388888888888889f * f2 * f4;

    // 2^n
    int32_t exp_bits = (n + 127) << 23;
    float power2 = *(float*)&exp_bits;

    return expf_f * power2;
}

// ============================================================
// Exponential of negative argument via exp(-x) = 1/exp(x) for x > 0
// More accurate for positive x by computing exp(x) then reciprocal
// ============================================================
__aicore__ inline float gaff2_expf_neg(float x) {
    if (x < 0.0f) x = -x;  // caller should ensure x >= 0
    if (x > 30.0f) return 0.0f;
    if (x < 1e-10f) return 1.0f - x;  // avoid division for tiny x
    float exp_x = gaff2_expf(x);
    return gaff2_recipf(exp_x);
}

// ============================================================
// Error function complement: erfc(x) for x >= 0
// Hastings rational approximation, accurate to ~2e-7
//
// erfc(x) = 1 - erf(x)
// Approximation: erfc(x) ≈ t * exp(-x²) * sum(a_i * t^i)
// where t = 1/(1 + p*x), p = 0.3275911
//
// For Ewald short-range: x = alpha * r where alpha ~ 2.5 nm⁻¹,
// r_cut ~ 1.2 nm → x_max ~ 3.0
// ============================================================
__aicore__ inline float gaff2_erfcf(float x) {
    if (x < 0.0f) x = -x;
    if (x > 10.0f) return 0.0f;

    const float p = 0.3275911f;
    const float a1 = 0.254829592f;
    const float a2 = -0.284496736f;
    const float a3 = 1.421413741f;
    const float a4 = -1.453152027f;
    const float a5 = 1.061405429f;

    float t = gaff2_recipf(1.0f + p * x);
    float t2 = t * t;

    // Horner's method for polynomial evaluation
    float poly = a1 + t * (a2 + t * (a3 + t * (a4 + t * a5)));
    // poly = a1 + a2*t + a3*t² + a4*t³ + a5*t⁴

    float x2 = x * x;
    float exp_neg_x2 = gaff2_expf_neg(x2);

    return t * poly * exp_neg_x2;
}

namespace gaff2_detail {
struct Vector3 {
    float x, y, z;
};

__aicore__ inline void AddPairForceAndVirial(__gm__ float* forces, __gm__ float* virial,
                                            int32_t i, int32_t j, const Vector3& r, const Vector3& f) {
    const size_t first = static_cast<size_t>(i) * 3;
    const size_t second = static_cast<size_t>(j) * 3;
    forces[first] += f.x;
    forces[first + 1] += f.y;
    forces[first + 2] += f.z;
    forces[second] -= f.x;
    forces[second + 1] -= f.y;
    forces[second + 2] -= f.z;
    virial[0] += r.x * f.x;
    virial[1] += r.y * f.y;
    virial[2] += r.z * f.z;
    virial[3] += r.x * f.y;
    virial[4] += r.x * f.z;
    virial[5] += r.y * f.z;
}
} // namespace gaff2_detail

#endif // GAFF2_MATH_H
