/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression for arm_kullback_leibler_f16 and
 * arm_kullback_leibler_f32 at the inputs their Helium loops took off the
 * plain C path: zeros, subnormals, values from 2^14 (2^126) up, negatives,
 * infinities, NaN, and quotients outside the type's normals. Built for
 * Helium and for the plain C paths; both images must pass.
 *
 * The reference is the plain C expression, pA * logf(pB / pA) summed and
 * negated, in IEEE arithmetic (this file is built without -ffast-math):
 *  - a NaN reference needs a NaN, an infinite one the same infinity;
 *  - a finite reference needs a finite result, within the bound of Arm's
 *    StatsTests suite for the type. A float16 result is not held to that
 *    bound, which is one for probabilities, when a pA above 1 takes the
 *    Helium loop (the cases say which) and in the sweeps unless the swept
 *    lane has a pA outside the loop's range, with which the kernel
 *    computes the block as plain C does: the loop's float16 logarithm
 *    misses the bound for a pA near pB. Such results outside it are
 *    counted and printed.
 * The cases of run_mve_kullback_leibler_special.py carry the reference of
 * its model, and the model here must give the class of each. The sweeps
 * put each pattern in turn into a lane of a vector of ordinary values, as
 * pA and as pB, against each fixed value of the runner; their references
 * come from the model here. A vector whose finite reference is beyond
 * half the type's range, the limit of the runner's cases, is skipped and
 * counted.
 *
 * float16 values are handled as bits, with conversions of this file's own:
 * Arm GNU 14.3.1 cannot run scalar float16 code built for +nomve.
 */
#include "ARMCM55.h"
#include "dsp/statistics_functions.h"
#include "dsp/statistics_functions_f16.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(KLS_F16_CALLER)
/* Second object of each image, built with the float16 kernel's flags. */
uint16_t kls_kullback_leibler_f16(const uint16_t *pSrcA, const uint16_t *pSrcB, uint32_t blockSize)
{
    float16_t result = arm_kullback_leibler_f16((const float16_t *)(const void *)pSrcA,
                                                (const float16_t *)(const void *)pSrcB, blockSize);
    uint16_t bits;
    memcpy(&bits, &result, sizeof(bits));
    return bits;
}
#else

#include "regression_checks.h"
#include "kullback_leibler_cases.h"

#define REPORT_LIMIT 12U
/* Guard elements after each input, which no path may need. */
#define GUARD 8U
#define GUARD16 0x7E00U
#define GUARD32 0x7FC00000U

enum { CLASS_FINITE, CLASS_PLUS_INF, CLASS_MINUS_INF, CLASS_NAN };
enum { F16, F32, TYPE_COUNT };

#if defined(ARM_MATH_MVEF)
#define IMAGE "helium"
#else
#define IMAGE "scalar"
#endif

extern void regression_console_init(void);
uint16_t kls_kullback_leibler_f16(const uint16_t *pSrcA, const uint16_t *pSrcB, uint32_t blockSize);

static const char *const fn_name[TYPE_COUNT] = {"arm_kullback_leibler_f16", "arm_kullback_leibler_f32"};
static const uint32_t lanes[TYPE_COUNT] = {8U, 4U};
static uint16_t a16[KLS_MAX_N + GUARD], b16[KLS_MAX_N + GUARD];
static uint32_t a32[KLS_MAX_N + GUARD], b32[KLS_MAX_N + GUARD];
static unsigned reported[TYPE_COUNT], model_failed, skipped[TYPE_COUNT];
/* Finite results outside the bound on inputs that are not held to it. */
static unsigned outside[TYPE_COUNT];
/* The finite result held to the bound that is farthest from its reference, in units of the bound. */
static double farthest[TYPE_COUNT];
static double base_term[TYPE_COUNT][KLS_BASE_ROWS][8];

static void fault_report(const char *name)
{
    printf("FAIL: %s (" IMAGE ")\n", name);
    exit(1);
}
void HardFault_Handler(void) { fault_report("HardFault"); }
void MemManage_Handler(void) { fault_report("MemManage"); }
void BusFault_Handler(void) { fault_report("BusFault"); }
void UsageFault_Handler(void) { fault_report("UsageFault"); }

static uint32_t bits_of(float32_t v)
{
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static float32_t f32_of(uint32_t b)
{
    float32_t v;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static float32_t f32_from_f16(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16, e = (h >> 10) & 0x1FU, m = h & 0x3FFU, b = 0;
    if (e == 0x1FU) {
        b = 0x7F800000U | (m << 13);
    } else if (e != 0U) {
        b = ((e + 112U) << 23) | (m << 13);
    } else if (m != 0U) {
        uint32_t shift = (uint32_t)__builtin_clz(m) - 21U;
        b = ((113U - shift) << 23) | (((m << shift) & 0x3FFU) << 13);
    }
    return f32_of(b | sign);
}

/* Round to nearest, ties to even, as the FPU converts. */
static uint16_t f16_from_f32(float32_t v)
{
    uint32_t b = bits_of(v), e = (b >> 23) & 0xFFU, m = b & 0x7FFFFFU, shift, q, rest, half;
    uint16_t sign = (uint16_t)((b >> 16) & 0x8000U);
    int32_t exponent = (int32_t)e - 127;
    if (e == 0xFFU) {
        return (uint16_t)(sign | 0x7C00U | (m != 0U ? 0x200U | (m >> 13) : 0U));
    }
    if (e == 0U) {
        return sign;
    }
    if (exponent > 15) {
        return (uint16_t)(sign | 0x7C00U);
    }
    shift = 13U + (exponent < -14 ? (uint32_t)(-14 - exponent) : 0U);
    if (shift > 25U) {
        return sign;
    }
    m |= 0x800000U;
    q = m >> shift;
    rest = m & ((1UL << shift) - 1U);
    half = 1UL << (shift - 1U);
    if (rest > half || (rest == half && (q & 1U) != 0U)) {
        q++;
    }
    /* A carry out of the mantissa moves into the exponent field, up to infinity. */
    return (uint16_t)(sign | (exponent >= -14 ? ((uint32_t)(exponent + 14) << 10) + q : q));
}

static int class32(uint32_t b)
{
    if (!regression_nonfinite_f32(&b)) {
        return CLASS_FINITE;
    }
    if ((b & 0x007FFFFFU) != 0U) {
        return CLASS_NAN;
    }
    return (b & 0x80000000U) != 0U ? CLASS_MINUS_INF : CLASS_PLUS_INF;
}

/* The result of the kernel as float32 bits: a float16 result converts exactly. */
static uint32_t call(int type, uint32_t n)
{
    if (type == F16) {
        return bits_of(f32_from_f16(kls_kullback_leibler_f16(a16, b16, n)));
    }
    return bits_of(arm_kullback_leibler_f32((const float32_t *)(const void *)a32,
                                            (const float32_t *)(const void *)b32, n));
}

/* One term of the plain C path. The float16 kernel divides in float32,
 * rounds the logarithm to float16 and multiplies in float16: the product
 * of two float16 values is exact in float32 and rounds once. */
static double model_term(int type, uint32_t i)
{
    if (type == F16) {
        float32_t pA = f32_from_f16(a16[i]), pB = f32_from_f16(b16[i]);
        float32_t logarithm = f32_from_f16(f16_from_f32(logf(pB / pA)));
        return (double)f32_from_f16(f16_from_f32(pA * logarithm));
    }
    return (double)(f32_of(a32[i]) * logf(f32_of(b32[i]) / f32_of(a32[i])));
}

/* The reference of the call on the first n elements, as a double, and the
 * largest magnitude a partial sum of its finite terms reaches. */
static double model_result(int type, uint32_t n, double *largest)
{
    double accum = 0.0;
    *largest = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        accum += model_term(type, i);
        if (!isnan(accum) && !isinf(accum) && fabs(accum) > *largest) {
            *largest = fabs(accum);
        }
    }
    return -accum;
}

static int class_of_reference(int type, double v)
{
    double limit = type == F16 ? 65520.0 : 3.4028235677973366e38;
    if (isnan(v)) {
        return CLASS_NAN;
    }
    if (fabs(v) >= limit) {
        return v > 0.0 ? CLASS_PLUS_INF : CLASS_MINUS_INF;
    }
    return CLASS_FINITE;
}

/* Whether pA is one the Helium loop inverts: a normal below 2^14 (2^126). */
static int loop_range(int type, uint32_t pA)
{
    return type == F16 ? (uint16_t)(pA - 0x0400U) < 0x7000U : pA - 0x00800000U < 0x7E000000U;
}

/* bounded: whether a finite result is held to the bound, or only counted when it is outside. */
static int right(int type, uint32_t got, int expected_class, double reference, int bounded)
{
    double bound_abs = type == F16 ? KLS_F16_BOUND_ABS : KLS_F32_BOUND_ABS;
    double bound_rel = type == F16 ? KLS_F16_BOUND_REL : KLS_F32_BOUND_REL;
    double error;
    if (expected_class != CLASS_FINITE) {
        return class32(got) == expected_class;
    }
    if (class32(got) != CLASS_FINITE) {
        return 0;
    }
    error = fabs((double)f32_of(got) - reference) / (bound_abs + bound_rel * fabs(reference));
    if (!bounded) {
        outside[type] += error > 1.0;
        return 1;
    }
    if (error > farthest[type]) {
        farthest[type] = error;
    }
    return error <= 1.0;
}

static void fill(int type, uint32_t base, uint32_t n)
{
    for (uint32_t i = 0; i < n + GUARD; i++) {
        if (type == F16) {
            a16[i] = i < n ? KLS_F16_BASE_A[base][i] : GUARD16;
            b16[i] = i < n ? KLS_F16_BASE_B[base][i] : GUARD16;
        } else {
            a32[i] = i < n ? KLS_F32_BASE_A[base][i] : GUARD32;
            b32[i] = i < n ? KLS_F32_BASE_B[base][i] : GUARD32;
        }
    }
}

static void place(int type, uint32_t i, uint32_t pA, uint32_t pB)
{
    if (type == F16) {
        a16[i] = (uint16_t)pA;
        b16[i] = (uint16_t)pB;
    } else {
        a32[i] = pA;
        b32[i] = pB;
    }
}

static unsigned run_cases(int type)
{
    const kls_case_t *cases = type == F16 ? KLS_F16_CASES : KLS_F32_CASES;
    uint32_t count = type == F16 ? KLS_F16_CASE_COUNT : KLS_F32_CASE_COUNT;
    unsigned failed = 0;
    for (uint32_t c = 0; c < count; c++) {
        const kls_case_t *t = &cases[c];
        double largest, reference;
        uint32_t got;
        fill(type, t->base, t->n);
        for (uint32_t k = 0; k < 2U; k++) {
            if (t->position[k] != KLS_NONE) {
                if (type == F16) {
                    place(type, t->position[k], KLS_F16_PAIRS[t->pair[k]][0], KLS_F16_PAIRS[t->pair[k]][1]);
                } else {
                    place(type, t->position[k], KLS_F32_PAIRS[t->pair[k]][0], KLS_F32_PAIRS[t->pair[k]][1]);
                }
            }
        }
        reference = model_result(type, t->n, &largest);
        if (class_of_reference(type, reference) != t->expected_class) {
            if (model_failed++ < REPORT_LIMIT) {
                printf("  %s case %u: the model here gives class %d, the runner's %u\n", fn_name[type],
                       (unsigned)c, class_of_reference(type, reference), (unsigned)t->expected_class);
            }
        }
        /* The value of the runner's model: the two models round alike. */
        reference = type == F16 ? (double)f32_from_f16((uint16_t)t->expected_bits) : (double)f32_of(t->expected_bits);
        got = call(type, t->n);
        if (!right(type, got, t->expected_class, reference, t->bounded)) {
            if (reported[type]++ < REPORT_LIMIT) {
                printf("  %s case %u (n %u, base %u, pairs %u at %u and %u at %u): class %u reference 0x%08X, "
                       "got 0x%08X\n", fn_name[type], (unsigned)c, (unsigned)t->n, (unsigned)t->base,
                       (unsigned)t->pair[0], (unsigned)t->position[0], (unsigned)t->pair[1],
                       (unsigned)t->position[1], (unsigned)t->expected_class,
                       (unsigned)bits_of((float32_t)reference), (unsigned)got);
            }
            failed++;
        }
    }
    return failed;
}

static uint32_t sweep_pattern(int type, uint32_t k)
{
    (void)type;
    return ((k & 1U) << 31) | (((k >> 1) & 0xFFU) << 23) | KLS_F32_SWEEP_MANTISSAS[k >> 9];
}

/* The terms of the ordinary values the sweeps put around a pattern. */
static void model_base_terms(int type)
{
    for (uint32_t base = 0; base < KLS_BASE_ROWS; base++) {
        fill(type, base, lanes[type]);
        for (uint32_t i = 0; i < lanes[type]; i++) {
            base_term[type][base][i] = model_term(type, i);
        }
    }
}

/* One vector of ordinary values with the pattern and the fixed value in
 * one lane; swept_b says which input takes the pattern. Returns whether
 * the kernel was wrong; a skipped vector is counted. */
static unsigned sweep_vector(int type, int swept_b, uint32_t pattern, uint32_t fixed, uint32_t base, uint32_t lane)
{
    double accum = 0.0, largest = 0.0, limit = type == F16 ? KLS_F16_SUM_LIMIT : KLS_F32_SUM_LIMIT;
    uint32_t n = lanes[type], got;
    int expected_class;
    fill(type, base, n);
    place(type, lane, swept_b ? fixed : pattern, swept_b ? pattern : fixed);
    for (uint32_t i = 0; i < n; i++) {
        accum += i == lane ? model_term(type, i) : base_term[type][base][i];
        if (!isnan(accum) && !isinf(accum) && fabs(accum) > largest) {
            largest = fabs(accum);
        }
    }
    expected_class = class_of_reference(type, -accum);
    if (expected_class == CLASS_FINITE && largest >= limit) {
        skipped[type]++;
        return 0;
    }
    got = call(type, n);
    /* The float32 loop meets the bound; the float16 result is held to it where the block is computed as
     * plain C computes it, which a pA outside the loop's range in the swept lane ensures. */
    if (!right(type, got, expected_class, -accum, type == F32 || !loop_range(type, swept_b ? fixed : pattern))) {
        if (reported[type]++ < REPORT_LIMIT) {
            printf("  %s sweep of %s, pattern 0x%08X against 0x%08X in lane %u: class %d reference 0x%08X, "
                   "got 0x%08X\n", fn_name[type], swept_b ? "pB" : "pA", (unsigned)pattern, (unsigned)fixed,
                   (unsigned)lane, expected_class, (unsigned)bits_of((float32_t)-accum), (unsigned)got);
        }
        return 1;
    }
    return 0;
}

/* Every float16 pattern in one lane, which its bits choose; each float32
 * pattern (sign, exponent and one of the runner's mantissas) in every
 * lane. */
static unsigned sweep(int type, int swept_b, uint32_t fixed)
{
    unsigned failed = 0;
    if (type == F16) {
        for (uint32_t k = 0; k < 0x10000U; k++) {
            failed += sweep_vector(type, swept_b, k, fixed, (k >> 3) % KLS_BASE_ROWS, (k + (k >> 10)) % 8U);
        }
        return failed;
    }
    for (uint32_t k = 0; k < 512U * (sizeof(KLS_F32_SWEEP_MANTISSAS) / sizeof(uint32_t)); k++) {
        for (uint32_t lane = 0; lane < 4U; lane++) {
            failed += sweep_vector(type, swept_b, sweep_pattern(type, k), fixed, (k + lane) % KLS_BASE_ROWS, lane);
        }
    }
    return failed;
}
int main(void)
{
    unsigned total = 0;
    regression_console_init();
    for (int type = 0; type < TYPE_COUNT; type++) {
        uint32_t count = type == F16 ? KLS_F16_CASE_COUNT : KLS_F32_CASE_COUNT;
        uint32_t vectors = type == F16 ? KLS_F16_SWEEP_VECTORS : KLS_F32_SWEEP_VECTORS;
        uint32_t fixed_count = type == F16 ? sizeof(KLS_F16_SWEEP_FIXED) / sizeof(KLS_F16_SWEEP_FIXED[0])
                                           : sizeof(KLS_F32_SWEEP_FIXED) / sizeof(KLS_F32_SWEEP_FIXED[0]);
        unsigned cases_failed = run_cases(type), sweep_failed = 0;
        model_base_terms(type);
        for (uint32_t f = 0; f < fixed_count; f++) {
            uint32_t fixed = type == F16 ? KLS_F16_SWEEP_FIXED[f] : KLS_F32_SWEEP_FIXED[f];
            sweep_failed += sweep(type, 0, fixed);
            sweep_failed += sweep(type, 1, fixed);
        }
        printf("INFO: %s: farthest finite result at %u thousandths of the bound, %u outside it on inputs not held "
               "to it, %u sweep vectors skipped\n", fn_name[type], (unsigned)(farthest[type] * 1000.0 + 0.5),
               outside[type], skipped[type]);
        if (cases_failed + sweep_failed != 0U) {
            printf("FAIL: %s %u of %u cases, %u of %u sweep vectors\n", fn_name[type], cases_failed,
                   (unsigned)count, sweep_failed, (unsigned)vectors);
        }
        total += cases_failed + sweep_failed;
    }
    if (model_failed != 0U) {
        printf("FAIL: %u cases where the model here and the runner's differ in class\n", model_failed);
    } else if (total == 0U) {
        printf("PASS: %u Kullback-Leibler cases, %u sweep vectors (" IMAGE ")\n",
               (unsigned)(KLS_F16_CASE_COUNT + KLS_F32_CASE_COUNT),
               (unsigned)(KLS_F16_SWEEP_VECTORS + KLS_F32_SWEEP_VECTORS));
    }
    return 0;
}
#endif
