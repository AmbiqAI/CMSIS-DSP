/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the Helium arm_cmplx_mag_q31 returns the scalar
 * path's result bit for bit. Per element the scalar path forms
 * s = ((q63_t)re * re >> 33) + ((q63_t)im * im >> 33) and returns
 * arm_sqrt_q31(s). The Helium path added the high halves before halving them
 * and took a table-based square root (FAST_VSQRT_Q31): its result could
 * differ by up to 138 LSB.
 *
 * Two checks:
 *  - the cases from run_mve_cmplx_mag_q31_exact.py, whose expected values are
 *    computed from the scalar formula in Python integers;
 *  - CMAG_Q31_RANDOM_BLOCKS blocks of 255 pseudo-random elements, with
 *    magnitudes spread over every exponent, checked against the scalar
 *    formula with the library's arm_sqrt_q31.
 * Each output block is followed by a canary. Every failure is reported, up to
 * a limit, so a negative control lists them.
 */
#include "ARMCM55.h"
#include "dsp/complex_math_functions.h"
#include "dsp/fast_math_functions.h"
#include <stdio.h>

#include "cmplx_mag_q31_cases.h"

#define RANDOM_N 255U
#define CANARY ((q31_t)0x5A5A5A5A)
#define REPORT_LIMIT 20U

extern void regression_console_init(void);

static q31_t dst[CMAG_Q31_MAX_N + 1U];
static q31_t src[2U * RANDOM_N];
static uint32_t rng_state = 0x2545F491U;
static unsigned reported;

static uint32_t next_random(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static q31_t scalar_mag(q31_t re, q31_t im)
{
    q31_t acc0 = (q31_t)(((q63_t)re * re) >> 33);
    q31_t acc1 = (q31_t)(((q63_t)im * im) >> 33);
    q31_t out = CANARY;
    (void)arm_sqrt_q31(acc0 + acc1, &out);
    return out;
}

static unsigned check_case(const cmag_q31_case_t *t)
{
    unsigned failed = 0;
    for (uint32_t i = 0; i <= t->n; i++) {
        dst[i] = CANARY;
    }
    arm_cmplx_mag_q31(&CMAG_Q31_IN[2U * t->offset], dst, t->n);
    for (uint32_t i = 0; i < t->n; i++) {
        q31_t expected = CMAG_Q31_EXPECTED[t->offset + i];
        if (dst[i] != expected) {
            if (reported++ < REPORT_LIMIT) {
                printf("FAIL: %s n=%u i=%u re=%ld im=%ld got %ld expected %ld\n", t->name, (unsigned)t->n,
                       (unsigned)i, (long)CMAG_Q31_IN[2U * (t->offset + i)],
                       (long)CMAG_Q31_IN[2U * (t->offset + i) + 1U], (long)dst[i], (long)expected);
            }
            failed++;
        }
    }
    if (dst[t->n] != CANARY) {
        printf("FAIL: %s n=%u wrote past the output\n", t->name, (unsigned)t->n);
        failed++;
    }
    return failed;
}

static unsigned check_random_block(uint32_t block)
{
    unsigned failed = 0;
    for (uint32_t i = 0; i < 2U * RANDOM_N; i++) {
        uint32_t r = next_random();
        src[i] = (q31_t)r >> (next_random() & 31U);
    }
    for (uint32_t i = 0; i <= RANDOM_N; i++) {
        dst[i] = CANARY;
    }
    arm_cmplx_mag_q31(src, dst, RANDOM_N);
    for (uint32_t i = 0; i < RANDOM_N; i++) {
        q31_t expected = scalar_mag(src[2U * i], src[2U * i + 1U]);
        if (dst[i] != expected) {
            if (reported++ < REPORT_LIMIT) {
                printf("FAIL: random block %u i=%u re=%ld im=%ld got %ld expected %ld\n", (unsigned)block,
                       (unsigned)i, (long)src[2U * i], (long)src[2U * i + 1U], (long)dst[i], (long)expected);
            }
            failed++;
        }
    }
    if (dst[RANDOM_N] != CANARY) {
        printf("FAIL: random block %u wrote past the output\n", (unsigned)block);
        failed++;
    }
    return failed;
}

int main(void)
{
    regression_console_init();
    const unsigned total = sizeof(CMAG_Q31_CASES) / sizeof(CMAG_Q31_CASES[0]);
    unsigned failed_cases = 0;
    unsigned failed_elements = 0;
    for (unsigned c = 0; c < total; c++) {
        unsigned f = check_case(&CMAG_Q31_CASES[c]);
        failed_elements += f;
        failed_cases += (f != 0U);
    }
    unsigned failed_random = 0;
    for (uint32_t b = 0; b < CMAG_Q31_RANDOM_BLOCKS; b++) {
        failed_random += check_random_block(b);
    }
    if (failed_cases || failed_random) {
        printf("FAIL: %u of %u arm_cmplx_mag_q31 cases (%u elements), %u of %u random elements\n", failed_cases,
               total, failed_elements, failed_random, (unsigned)(CMAG_Q31_RANDOM_BLOCKS * RANDOM_N));
        return 1;
    }
    printf("PASS: %u arm_cmplx_mag_q31 cases and %u random elements bit-exact\n", total,
           (unsigned)(CMAG_Q31_RANDOM_BLOCKS * RANDOM_N));
    return 0;
}
