/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Corstone-300 regression: the scalar arm_cmplx_mag_f32 bit for bit against
 * cmplx_mag_f32_reference, Arm's one-sample loop compiled with the kernel's
 * flags, so a fused multiply-add or -ffast-math applies to both alike.
 *
 * Inputs: every pair of 20 special values (zeros, subnormals, sums that
 * overflow or underflow, infinities, NaNs), random bit patterns, random
 * values at three scales, a NaN at each position of lengths 1-9, every
 * length 0-17, and in-place calls. A canary after the output catches a write
 * past it. Under -ffinite-math-only (-ffast-math) the result for a NaN or
 * infinite input is not defined, so those inputs are left out.
 */
#include "arm_math.h"
#include <stdio.h>
#include <string.h>

#ifndef CMPLX_MAG_BUILD
#define CMPLX_MAG_BUILD "unnamed"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#define FINITE_ONLY 1
#else
#define FINITE_ONLY 0
#endif
#define MAX_N 1027U
#define CANARY 0xDEADBEEFU

extern void regression_console_init(void);
void cmplx_mag_f32_reference(const float32_t *pSrc, float32_t *pDst, uint32_t numSamples);

static float32_t src[2U * MAX_N], src2[2U * MAX_N], got[MAX_N + 1U], want[MAX_N + 1U];
static uint32_t seed = 1U;
static unsigned cases;

static uint32_t next(void)
{
    seed = seed * 1664525U + 1013904223U;
    return seed;
}
static uint32_t nonfinite(uint32_t u)
{
    return (u & 0x7F800000U) == 0x7F800000U;
}
/* A random bit pattern; with FINITE_ONLY, an all-ones exponent loses its lowest bit. */
static uint32_t next_bits(void)
{
    uint32_t u = next();
    return (FINITE_ONLY && nonfinite(u)) ? u ^ 0x00800000U : u;
}
static float32_t from_bits(uint32_t u)
{
    float32_t f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
static uint32_t bits(float32_t f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static int compare(const char *set, const float32_t *in, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        if (bits(got[i]) != bits(want[i])) {
            printf("FAIL: %s n=%u i=%u re=%08lx im=%08lx got %08lx expected %08lx\n", set, (unsigned)n, (unsigned)i,
                   (unsigned long)bits(in[2U * i]), (unsigned long)bits(in[2U * i + 1U]),
                   (unsigned long)bits(got[i]), (unsigned long)bits(want[i]));
            return 1;
        }
    }
    if (bits(got[n]) != CANARY) {
        printf("FAIL: %s n=%u wrote past the end\n", set, (unsigned)n);
        return 1;
    }
    cases++;
    return 0;
}

static int run(const char *set, uint32_t n)
{
    got[n] = from_bits(CANARY);
    want[n] = from_bits(CANARY);
    arm_cmplx_mag_f32(src, got, n);
    cmplx_mag_f32_reference(src, want, n);
    return compare(set, src, n);
}

static int run_in_place(uint32_t n)
{
    memcpy(src2, src, sizeof(src));
    arm_cmplx_mag_f32(src2, src2, n);
    cmplx_mag_f32_reference(src, want, n);
    memcpy(got, src2, n * sizeof(float32_t));
    got[n] = from_bits(CANARY);
    want[n] = from_bits(CANARY);
    return compare("in-place", src, n);
}

int main(void)
{
    static const uint32_t special[] = {
        0x00000000U, 0x80000000U, 0x00000001U, 0x80000001U, 0x007FFFFFU, 0x00800000U, 0x1F800000U,
        0x1F7FFFFFU, 0x20000000U, 0x3F800000U, 0xBF800000U, 0x5F7FFFFFU, 0x5F800000U, 0x7F7FFFFFU,
        0xFF7FFFFFU, 0x7F800000U, 0xFF800000U, 0x7FC00000U, 0xFFC00000U, 0x7F800001U};
    uint32_t value[sizeof(special) / sizeof(special[0])];
    uint32_t ns = 0;
    unsigned failed = 0;

    regression_console_init();
    for (uint32_t i = 0; i < sizeof(special) / sizeof(special[0]); i++) {
        if (!(FINITE_ONLY && nonfinite(special[i]))) {
            value[ns++] = special[i];
        }
    }
    for (uint32_t i = 0; i < ns; i++) {
        for (uint32_t j = 0; j < ns; j++) {
            src[2U * (i * ns + j)] = from_bits(value[i]);
            src[2U * (i * ns + j) + 1U] = from_bits(value[j]);
        }
    }
    failed += run("specials", ns * ns);
    for (unsigned r = 0; r < 8U; r++) {
        for (uint32_t i = 0; i < 2U * MAX_N; i++) {
            src[i] = from_bits(next_bits());
        }
        failed += run("bits", MAX_N - r);
    }
    for (unsigned r = 0; r < 9U; r++) {
        static const float32_t scale[3] = {1.0f, 1.8e19f, 1.1e-19f};
        for (uint32_t i = 0; i < 2U * MAX_N; i++) {
            src[i] = (float32_t)(int32_t)next() * (scale[r % 3U] / 2147483648.0f);
        }
        failed += run("values", MAX_N - r);
    }
    for (uint32_t n = 1; !FINITE_ONLY && n <= 9U; n++) {
        for (uint32_t k = 0; k < n; k++) {
            for (uint32_t i = 0; i < 2U * n; i++) {
                src[i] = (float32_t)(int32_t)next() * (1.0f / 2147483648.0f);
            }
            src[2U * k + (k & 1U)] = from_bits(0x7FC00000U | k);
            failed += run("nan-position", n);
        }
    }
    for (uint32_t n = 0; n <= 17U; n++) {
        failed += run("length", n);
    }
    for (unsigned r = 0; r < 4U; r++) {
        for (uint32_t i = 0; i < 2U * MAX_N; i++) {
            src[i] = (r & 1U) ? from_bits(next_bits()) : (float32_t)(int32_t)next() * (1.0f / 2147483648.0f);
        }
        failed += run_in_place(MAX_N - r);
    }
    if (failed) {
        printf("FAIL: %u of %u runs (%s)\n", failed, failed + cases, CMPLX_MAG_BUILD);
        return 1;
    }
    printf("PASS: %u arm_cmplx_mag_f32 runs bit-identical to the reference (%s)\n", cases, CMPLX_MAG_BUILD);
    return 0;
}
