/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the Helium arm_cmplx_mult_cmplx_q15,
 * arm_cmplx_mult_cmplx_q31 and arm_cmplx_dot_prod_q31 return their scalar
 * paths' results bit for bit.
 *
 * The scalar multiplications truncate each product, by 17 bits (q15) or 33
 * bits (q31), before the sum, so the 3.13 and 3.29 outputs reach +-0.5; the
 * Helium paths used vqdmlsdh/vqdmladhx, which saturate the doubled sum at
 * +-1 before the shift by 2, and clamped at +-0.25. The scalar dot product
 * truncates each product by 14 bits into a 16.48 sum; the Helium path rounded
 * the sum at bit 8 with vrmlsldavh/vrmlaldavhx.
 *
 * The cases and their expected results come from
 * run_mve_cmplx_q31_q15_exact.py, which computes them from the scalar
 * formulas in Python integers. Every case is checked, including that the
 * multiplications write nothing past 2 * numSamples outputs; each failure is
 * reported, so a negative control lists them all.
 */
#include "ARMCM55.h"
#include "dsp/complex_math_functions.h"
#include <stdio.h>

#include "cmplx_exact_cases.h"

#define GUARD 16U
#define SENTINEL_Q15 ((q15_t)0x5A5A)
#define SENTINEL_Q31 ((q31_t)0x5A5A5A5A)

extern void regression_console_init(void);

static q15_t dst_q15[2U * CMPLX_MAX_N + GUARD];
static q31_t dst_q31[2U * CMPLX_MAX_N + GUARD];

static unsigned check_mult_q15(void)
{
    unsigned failed = 0;
    for (unsigned c = 0; c < MULT_Q15_COUNT; c++) {
        const cmplx_case_t *t = &MULT_Q15_CASES[c];
        const unsigned outputs = 2U * t->n;
        for (unsigned i = 0; i < 2U * CMPLX_MAX_N + GUARD; i++) {
            dst_q15[i] = SENTINEL_Q15;
        }
        arm_cmplx_mult_cmplx_q15(&MULT_Q15_A[2U * t->offset], &MULT_Q15_B[2U * t->offset], dst_q15, t->n);
        for (unsigned i = 0; i < outputs + GUARD; i++) {
            const q15_t want = i < outputs ? MULT_Q15_EXPECTED[2U * t->offset + i] : SENTINEL_Q15;
            if (dst_q15[i] != want) {
                printf("FAIL: arm_cmplx_mult_cmplx_q15 %s n=%u element %u got %d expected %d\n", t->name,
                       (unsigned)t->n, i, (int)dst_q15[i], (int)want);
                failed++;
                break;
            }
        }
    }
    return failed;
}

static unsigned check_mult_q31(void)
{
    unsigned failed = 0;
    for (unsigned c = 0; c < MULT_Q31_COUNT; c++) {
        const cmplx_case_t *t = &MULT_Q31_CASES[c];
        const unsigned outputs = 2U * t->n;
        for (unsigned i = 0; i < 2U * CMPLX_MAX_N + GUARD; i++) {
            dst_q31[i] = SENTINEL_Q31;
        }
        arm_cmplx_mult_cmplx_q31(&MULT_Q31_A[2U * t->offset], &MULT_Q31_B[2U * t->offset], dst_q31, t->n);
        for (unsigned i = 0; i < outputs + GUARD; i++) {
            const q31_t want = i < outputs ? MULT_Q31_EXPECTED[2U * t->offset + i] : SENTINEL_Q31;
            if (dst_q31[i] != want) {
                printf("FAIL: arm_cmplx_mult_cmplx_q31 %s n=%u element %u got %ld expected %ld\n", t->name,
                       (unsigned)t->n, i, (long)dst_q31[i], (long)want);
                failed++;
                break;
            }
        }
    }
    return failed;
}

static unsigned check_dot_q31(void)
{
    unsigned failed = 0;
    for (unsigned c = 0; c < DOT_Q31_COUNT; c++) {
        const cmplx_case_t *t = &DOT_Q31_CASES[c];
        q63_t re = (q63_t)0x5A5A5A5A5A5A5A5ALL;
        q63_t im = (q63_t)0x5A5A5A5A5A5A5A5ALL;
        arm_cmplx_dot_prod_q31(&DOT_Q31_A[2U * t->offset], &DOT_Q31_B[2U * t->offset], t->n, &re, &im);
        if (re != DOT_Q31_EXPECTED[2U * c] || im != DOT_Q31_EXPECTED[2U * c + 1U]) {
            printf("FAIL: arm_cmplx_dot_prod_q31 %s n=%u got (%lld, %lld) expected (%lld, %lld)\n", t->name,
                   (unsigned)t->n, (long long)re, (long long)im, (long long)DOT_Q31_EXPECTED[2U * c],
                   (long long)DOT_Q31_EXPECTED[2U * c + 1U]);
            failed++;
        }
    }
    return failed;
}

int main(void)
{
    regression_console_init();
    const unsigned total = MULT_Q15_COUNT + MULT_Q31_COUNT + DOT_Q31_COUNT;
    const unsigned failed = check_mult_q15() + check_mult_q31() + check_dot_q31();
    if (failed) {
        printf("FAIL: %u of %u complex q15/q31 cases\n", failed, total);
        return 1;
    }
    printf("PASS: %u complex q15/q31 cases bit-exact\n", total);
    return 0;
}
