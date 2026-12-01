/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression for arm_vlog_q15/q31, arm_vlog_f32, arm_vexp_f32 and
 * arm_atan2_f32. Built for Helium and for +nomve; both images must pass.
 *
 *  - vlog_q15/q31 return the scalar path's result bit for bit: the cases from
 *    run_mve_fast_math_exact.py (expected values from a Python port of the
 *    scalar code), every q15 input, and FM_RANDOM_BLOCKS blocks of random q31
 *    inputs over every exponent, against the scalar path of the same source
 *    (ref_vlog_q15/q31, built with ARM_MATH_AUTOVECTORIZE).
 *  - vlog_f32/vexp_f32 against the target's logf/expf: an infinite or NaN
 *    reference needs the same class (and sign, for infinity); a finite one a
 *    finite result within the hct FastMath tolerance. Inputs: the edges
 *    (zeros, subnormals, negatives, infinities, NaN, overflow), random bit
 *    patterns, and every float in [88, 89] for vexp.
 *  - atan2_f32: (+-0, x < 0) gives +-pi, (+-0, +-0) ARM_MATH_NANINF with the
 *    output untouched, and (y, +-0) +-pi/2.
 * Each output block is followed by a canary.
 */
#include "ARMCM55.h"
#include "dsp/fast_math_functions.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "fast_math_cases.h"

#define BLOCK 255U
#define CANARY32 0x5A5A5A5AU
#define CANARY16 ((q15_t)0x5A5A)
#define REPORT_LIMIT 20U
#define F32_ATOL 1e-5f
#define F32_RTOL 1.3e-6f

extern void regression_console_init(void);
void ref_vlog_q15(const q15_t *pSrc, q15_t *pDst, uint32_t blockSize);
void ref_vlog_q31(const q31_t *pSrc, q31_t *pDst, uint32_t blockSize);

static q15_t in15[FM_MAX_N], out15[FM_MAX_N + 1U], ref15[FM_MAX_N];
static q31_t in31[FM_MAX_N], out31[FM_MAX_N + 1U], ref31[FM_MAX_N];
static float32_t inf32[FM_MAX_N], outf32[FM_MAX_N + 1U];
static uint32_t rng_state = 0x2545F491U;
static unsigned reported;

static uint32_t next_random(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static uint32_t bits_of(float32_t v)
{
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static float32_t from_bits(uint32_t b)
{
    float32_t v;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static void report(const char *what, uint32_t i, uint32_t in, uint32_t exp, uint32_t got)
{
    if (reported < REPORT_LIMIT) {
        printf("  %s [%u] in 0x%08X: expected 0x%08X, got 0x%08X\n", what, (unsigned)i, (unsigned)in,
               (unsigned)exp, (unsigned)got);
    }
    reported++;
}

/* got matches ref: same class for infinity (and sign) and NaN; otherwise a
 * finite value within the tolerance. */
static int f32_matches(float32_t got, float32_t ref)
{
    uint32_t g = bits_of(got), r = bits_of(ref);
    if ((r & 0x7F800000U) == 0x7F800000U) {
        if (r & 0x007FFFFFU) {
            return (g & 0x7F800000U) == 0x7F800000U && (g & 0x007FFFFFU) != 0U;
        }
        return g == r;
    }
    if ((g & 0x7F800000U) == 0x7F800000U) {
        return 0;
    }
    return fabsf(got - ref) <= F32_ATOL + F32_RTOL * fabsf(ref);
}

static unsigned vlog_q15_block(const char *name, uint32_t n, const q15_t *expected)
{
    unsigned failed = 0;
    for (uint32_t i = 0; i <= n; i++) {
        out15[i] = CANARY16;
    }
    arm_vlog_q15(in15, out15, n);
    if (expected == NULL) {
        ref_vlog_q15(in15, ref15, n);
        expected = ref15;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (out15[i] != expected[i]) {
            report(name, i, (uint16_t)in15[i], (uint16_t)expected[i], (uint16_t)out15[i]);
            failed++;
        }
    }
    if (out15[n] != CANARY16) {
        printf("  %s: canary overwritten\n", name);
        failed++;
    }
    return failed;
}

static unsigned vlog_q31_block(const char *name, uint32_t n, const q31_t *expected)
{
    unsigned failed = 0;
    for (uint32_t i = 0; i <= n; i++) {
        out31[i] = (q31_t)CANARY32;
    }
    arm_vlog_q31(in31, out31, n);
    if (expected == NULL) {
        ref_vlog_q31(in31, ref31, n);
        expected = ref31;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (out31[i] != expected[i]) {
            report(name, i, (uint32_t)in31[i], (uint32_t)expected[i], (uint32_t)out31[i]);
            failed++;
        }
    }
    if (out31[n] != (q31_t)CANARY32) {
        printf("  %s: canary overwritten\n", name);
        failed++;
    }
    return failed;
}

/* exp_fn != 0: arm_vexp_f32 against expf; otherwise arm_vlog_f32 against logf.
 * The kernel runs on n elements; the first n_check are compared. */
static unsigned f32_block_part(const char *name, uint32_t n, uint32_t n_check, int exp_fn)
{
    unsigned failed = 0;
    for (uint32_t i = 0; i <= n; i++) {
        outf32[i] = from_bits(CANARY32);
    }
    if (exp_fn) {
        arm_vexp_f32(inf32, outf32, n);
    } else {
        arm_vlog_f32(inf32, outf32, n);
    }
    for (uint32_t i = 0; i < n_check; i++) {
        float32_t ref = exp_fn ? expf(inf32[i]) : logf(inf32[i]);
        if (!f32_matches(outf32[i], ref)) {
            report(name, i, bits_of(inf32[i]), bits_of(ref), bits_of(outf32[i]));
            failed++;
        }
    }
    if (bits_of(outf32[n]) != CANARY32) {
        printf("  %s: canary overwritten\n", name);
        failed++;
    }
    return failed;
}

static unsigned f32_block(const char *name, uint32_t n, int exp_fn)
{
    return f32_block_part(name, n, n, exp_fn);
}

static unsigned run_fixed_cases(unsigned *cases_failed)
{
    unsigned failed = 0;
    for (uint32_t c = 0; c < sizeof(FM_Q15_CASES) / sizeof(FM_Q15_CASES[0]); c++) {
        const fm_case_t *t = &FM_Q15_CASES[c];
        memcpy(in15, &FM_Q15_IN[t->offset], t->n * sizeof(q15_t));
        unsigned f = vlog_q15_block(t->name, t->n, &FM_Q15_EXPECTED[t->offset]);
        f += vlog_q15_block(t->name, t->n, NULL);
        if (f) {
            printf("  vlog_q15 %s: %u mismatches\n", t->name, f);
            (*cases_failed)++;
        }
        failed += f;
    }
    for (uint32_t c = 0; c < sizeof(FM_Q31_CASES) / sizeof(FM_Q31_CASES[0]); c++) {
        const fm_case_t *t = &FM_Q31_CASES[c];
        memcpy(in31, &FM_Q31_IN[t->offset], t->n * sizeof(q31_t));
        unsigned f = vlog_q31_block(t->name, t->n, &FM_Q31_EXPECTED[t->offset]);
        f += vlog_q31_block(t->name, t->n, NULL);
        if (f) {
            printf("  vlog_q31 %s: %u mismatches\n", t->name, f);
            (*cases_failed)++;
        }
        failed += f;
    }
    return failed;
}

static unsigned run_float_cases(unsigned *cases_failed)
{
    unsigned failed = 0;
    for (uint32_t c = 0; c < sizeof(FM_F32_CASES) / sizeof(FM_F32_CASES[0]); c++) {
        const fm_f32_case_t *t = &FM_F32_CASES[c];
        for (uint32_t i = 0; i < t->n; i++) {
            inf32[i] = from_bits(FM_F32_IN[t->offset + i]);
        }
        unsigned f = f32_block(t->name, t->n, t->exp_fn);
        if (f) {
            printf("  %s %s: %u mismatches\n", t->exp_fn ? "vexp_f32" : "vlog_f32", t->name, f);
            (*cases_failed)++;
        }
        failed += f;
    }
    return failed;
}

static unsigned run_atan2_cases(unsigned *cases_failed)
{
    unsigned failed = 0;
    for (uint32_t c = 0; c < sizeof(FM_ATAN2_CASES) / sizeof(FM_ATAN2_CASES[0]); c++) {
        const fm_atan2_case_t *t = &FM_ATAN2_CASES[c];
        float32_t out = from_bits(CANARY32);
        arm_status status = arm_atan2_f32(from_bits(t->y), from_bits(t->x), &out);
        if (status != t->status || bits_of(out) != t->result) {
            printf("  atan2_f32 (0x%08X, 0x%08X): expected %d 0x%08X, got %d 0x%08X\n", (unsigned)t->y,
                   (unsigned)t->x, (int)t->status, (unsigned)t->result, (int)status, (unsigned)bits_of(out));
            (*cases_failed)++;
            failed++;
        }
    }
    return failed;
}

/* Lengths are multiples of 8, so every input takes the Helium path (the
 * fixed cases cover the scalar tails). */
static unsigned q15_exhaustive(void)
{
    static const uint32_t lengths[] = {8, 16, 24, 248};
    unsigned failed = 0;
    uint32_t value = 0, k = 0;
    while (value < 0x10000U) {
        uint32_t n = lengths[k++ % (sizeof(lengths) / sizeof(lengths[0]))];
        if (n > 0x10000U - value) {
            n = 0x10000U - value;
        }
        for (uint32_t i = 0; i < n; i++) {
            in15[i] = (q15_t)(uint16_t)(value + i);
        }
        failed += vlog_q15_block("vlog_q15 all", n, NULL);
        value += n;
    }
    if (failed) {
        printf("  vlog_q15 all: %u of 65536 inputs mismatch\n", failed);
    }
    return failed;
}

static unsigned q31_random(uint32_t *checked)
{
    unsigned failed = 0;
    for (uint32_t b = 0; b < FM_RANDOM_BLOCKS; b++) {
        uint32_t n = (b & 1U) ? BLOCK : 1U + next_random() % BLOCK;
        for (uint32_t i = 0; i < n; i++) {
            /* every exponent: shift a random word right by 0..31 */
            uint32_t r = next_random();
            in31[i] = (q31_t)(r >> (next_random() & 31U));
        }
        failed += vlog_q31_block("vlog_q31 random", n, NULL);
        *checked += n;
    }
    return failed;
}

static unsigned f32_random(uint32_t *checked)
{
    unsigned failed = 0, sub_failed = 0, sub_n = 0, sub_neg = 0;
    for (uint32_t b = 0; b < FM_RANDOM_BLOCKS / 4U; b++) {
        uint32_t n = (b & 1U) ? BLOCK : 1U + next_random() % BLOCK;
        /* random bit patterns; every fourth block subnormals and zeros of either sign */
        int sub = (b & 3U) == 3U;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t r = next_random();
            uint32_t k = next_random() & 15U;
            inf32[i] = from_bits(sub ? (r & 0x80000000U) | ((r & 0x007FFFFFU) >> k) : r);
            if (sub && (bits_of(inf32[i]) & 0x7F800000U) != 0U) {
                printf("  vlog_f32 subnormal [%u]: 0x%08X is not subnormal\n", (unsigned)i,
                       (unsigned)bits_of(inf32[i]));
                failed++;
            }
        }
        if (sub) {
            unsigned f = f32_block("vlog_f32 subnormal", n, 0);
            for (uint32_t i = 0; i < n; i++) {
                sub_neg += bits_of(inf32[i]) >> 31;
            }
            sub_failed += f;
            sub_n += n;
            failed += f;
        } else {
            failed += f32_block("vlog_f32 random", n, 0);
        }
        for (uint32_t i = 0; i < n; i++) {
            uint32_t r = next_random();
            /* uniform over [-110, 110) and random bit patterns */
            inf32[i] = (b & 1U) ? from_bits(r) : -110.0f + 220.0f * (float32_t)(r >> 8) / 16777216.0f;
        }
        failed += f32_block("vexp_f32 random", n, 1);
        *checked += 2U * n;
    }
    if (sub_failed) {
        printf("  vlog_f32 subnormal blocks: %u of %u elements (%u negative) mismatch\n", sub_failed, sub_n,
               sub_neg);
    }
    /* every float in [88, 89], where expf overflows, through the Helium path:
     * blocks are a multiple of 4 and the last is padded with uncompared values */
    for (uint32_t v = bits_of(88.0f); v <= bits_of(89.0f);) {
        uint32_t n = BLOCK & ~3U;
        if (n > bits_of(89.0f) - v + 1U) {
            n = bits_of(89.0f) - v + 1U;
        }
        uint32_t padded = (n + 3U) & ~3U;
        for (uint32_t i = 0; i < padded; i++) {
            inf32[i] = from_bits(v + i);
        }
        failed += f32_block_part("vexp_f32 [88, 89]", padded, n, 1);
        *checked += n;
        v += n;
    }
    return failed;
}

int main(void)
{
    regression_console_init();
    unsigned cases_failed = 0, failed = 0, random_failed = 0;
    uint32_t q31_checked = 0, f32_checked = 0;
    failed += run_fixed_cases(&cases_failed);
    failed += run_float_cases(&cases_failed);
    failed += run_atan2_cases(&cases_failed);
    random_failed += q15_exhaustive();
    random_failed += q31_random(&q31_checked);
    random_failed += f32_random(&f32_checked);
    if (failed == 0U && random_failed == 0U) {
        printf("PASS: %u fast math cases, 65536 vlog_q15 inputs, %u vlog_q31 and %u f32 random elements\n",
               (unsigned)FM_CASE_COUNT, (unsigned)q31_checked, (unsigned)f32_checked);
    } else {
        printf("FAIL: %u of %u fast math cases (%u elements), %u random elements\n", cases_failed,
               (unsigned)FM_CASE_COUNT, failed, random_failed);
    }
    return 0;
}
