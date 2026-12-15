// SPDX-FileCopyrightText: Copyright (c) 2002-2019 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// OpenCL port of the qualified Windows FP32 hinge-angle reference.
// See LICENSE.AMD-win-libm.txt and the public numeric source:
// https://github.com/amd/win-libm/blob/master/atan2f.c
// No runtime lookup of a host library. No C errno / fenv side effects.
#ifndef NEDO_ATAN2_REF221_CL_INCLUDED
#define NEDO_ATAN2_REF221_CL_INCLUDED

#if defined(cl_khr_fp64)
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#elif !defined(__opencl_c_fp64)
#error "nedo_atan2_ref221 requires OpenCL FP64"
#endif

#define NEDO_A221_D(word) as_double((ulong)(word))

// Each volatile private store makes this one isolated binary64 operation;
// no FMA/reassociation across the polynomial. Do not use fast/finite math.
static inline double nedo_a221_mul(const double a, const double b)
{
    volatile double r = a * b;
    return r;
}
static inline double nedo_a221_add(const double a, const double b)
{
    volatile double r = a + b;
    return r;
}
static inline double nedo_a221_div(const double a, const double b)
{
    volatile double r = a / b;
    return r;
}

static inline int nedo_a221_exponent(const double a)
{
    return (int)((as_ulong(a) >> 52) & 2047UL);
}

static inline double nedo_a221_promote_magnitude(const uint bits)
{
    // Read input subnormals as integer mantissas to avoid an FP32 DAZ mode.
    if (bits < 0x00800000U) {
        return nedo_a221_mul((double)bits, NEDO_A221_D(0x36a0000000000000UL));
    }
    return (double)as_float(bits);
}

static inline uint nedo_a221_signed_bits(const double a, const uint sign)
{
    const double mag = as_double(as_ulong(a) & 0x7fffffffffffffffUL);
    if (mag < NEDO_A221_D(0x3810000000000000UL)) {
        // In the subnormal interval, RTE(mag * 2^149) is exactly the FP32 word,
        // including the halfway-to-zero and halfway-to-the-first-normal cases.
        // Construct bits rather than relying on a device's FP32 flush policy.
        return convert_uint_rte(nedo_a221_mul(mag, NEDO_A221_D(0x4940000000000000UL))) | sign;
    }
    return (as_uint(convert_float_rte(mag)) & 0x7fffffffU) | sign;
}

static inline uint nedo_atan2_ref221_bits(const uint yy, const uint xx, __global const double *table)
{
    const uint ax = xx & 0x7fffffffU;
    const uint ay = yy & 0x7fffffffU;
    const uint sy = yy & 0x80000000U;
    const int xneg = (xx & 0x80000000U) != 0U;
    const uint inf = 0x7f800000U;
    const double pi      = NEDO_A221_D(0x400921fb54442d18UL);
    const double pi2     = NEDO_A221_D(0x3ff921fb54442d18UL);
    const double pi4     = NEDO_A221_D(0x3fe921fb54442d18UL);
    const double three_pi4 = NEDO_A221_D(0x4002d97c7f3321d2UL);

    // Prefer the x-side NaN; quiet but do not canonicalize its payload/sign.
    if (ax > inf) return xx | 0x00400000U;
    if (ay > inf) return yy | 0x00400000U;
    if (ay == 0U) return xneg ? nedo_a221_signed_bits(pi, sy) : sy;
    if (ax == 0U) return nedo_a221_signed_bits(pi2, sy);
    if (ax == inf && ay == inf) return nedo_a221_signed_bits(xneg ? three_pi4 : pi4, sy);
    if (ax == inf) return xneg ? nedo_a221_signed_bits(pi, sy) : sy;
    if (ay == inf) return nedo_a221_signed_bits(pi2, sy);

    double u = nedo_a221_promote_magnitude(ax);
    double v = nedo_a221_promote_magnitude(ay);
    const int delta = nedo_a221_exponent(v) - nedo_a221_exponent(u);
    if (delta > 26) return nedo_a221_signed_bits(pi2, sy);
    if (!xneg && delta < -13) {
        if (delta < -150) return sy;
        if (delta < -126) {
            const double up = NEDO_A221_D(0x4630000000000000UL);
            const double down = NEDO_A221_D(0x39b0000000000000UL);
            return nedo_a221_signed_bits(nedo_a221_mul(nedo_a221_div(nedo_a221_mul(v, up), u), down), sy);
        }
        return nedo_a221_signed_bits(nedo_a221_div(v, u), sy);
    }
    if (xneg && delta < -26) return nedo_a221_signed_bits(pi, sy);

    const int swap = u < v;
    if (swap) {
        const double old_u = u;
        u = v;
        v = old_u;
    }
    const double rat = nedo_a221_div(v, u);
    double q = rat;
    if (rat > (double)0.0625f) {
        // With ordered positive magnitudes, 0 < rat <= 1 and 16 <= j <= 256.
        const int j = convert_int_rtz(nedo_a221_add(nedo_a221_mul((double)256.0f, rat), (double)0.5f));
        const double p = nedo_a221_mul((double)256.0f, v);
        const double s = nedo_a221_mul((double)256.0f, u);
        const double jd = (double)j;
        const double numerator = nedo_a221_add(p, -nedo_a221_mul(jd, u));
        const double denominator = nedo_a221_add(s, nedo_a221_mul(jd, v));
        const double rem = nedo_a221_div(numerator, denominator);
        const double r2 = nedo_a221_mul(rem, rem);
        const double c = NEDO_A221_D(0x3fd5555555550877UL);
        q = nedo_a221_add(nedo_a221_add(table[j - 16], rem), -nedo_a221_mul(nedo_a221_mul(rem, r2), c));
    } else if (rat >= NEDO_A221_D(0x3f1a36e2eb1c432dUL)) {
        const double r2 = nedo_a221_mul(rat, rat);
        const double p3 = NEDO_A221_D(0x3fd5555555555538UL);
        const double p5 = NEDO_A221_D(0x3fc99999999643a3UL);
        const double p7 = NEDO_A221_D(0x3fc2492482bd6be1UL);
        const double coef = nedo_a221_add(p3, -nedo_a221_mul(r2, nedo_a221_add(p5, -nedo_a221_mul(r2, p7))));
        q = nedo_a221_add(rat, -nedo_a221_mul(nedo_a221_mul(rat, r2), coef));
    }
    if (swap) q = nedo_a221_add(pi2, -q);
    if (xneg) q = nedo_a221_add(pi, -q);
    return nedo_a221_signed_bits(q, sy);
}

// table is 241 FP64 values for atan(j/256), j = 16 through 256.
static inline float nedo_atan2_ref221(float y, float x, __global const double *table)
{
    return as_float(nedo_atan2_ref221_bits(as_uint(y), as_uint(x), table));
}

#undef NEDO_A221_D
#endif // NEDO_ATAN2_REF221_CL_INCLUDED
