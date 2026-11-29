/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: arm_dot_prod_q31 and arm_power_q31 truncate each
 * 2.62 product to 2.48 by discarding its low 14 bits and add the 2.48 values
 * without saturation, as their documentation states and the scalar paths do.
 * The Helium paths accumulated with vrmlaldavhaq, which rounds the running
 * sum at bit 8, and shifted the total by 6 afterwards: their 16.48 result
 * could differ from the documented one in its low bits (four squares of
 * 100000 gave 2441406 instead of 2441404).
 *
 * The cases and their expected results come from
 * run_mve_q31_product_truncation.py, which computes them in Python integers
 * (wrapped to 64 bits, as the unsaturated accumulator wraps). Every prefix
 * length in Q31_TRUNC_SIZES is checked, covering the empty block, every tail
 * length and several full vectors. A failing kernel is reported and the run
 * continues with the other one, so a negative control shows both.
 */
#include "ARMCM55.h"
#include "dsp/basic_math_functions.h"
#include "dsp/statistics_functions.h"
#include <stdio.h>

#include "q31_trunc_cases.h"

extern void regression_console_init(void);

static unsigned cases;

static unsigned check_dot(void)
{
    for (unsigned s = 0; s < sizeof(Q31_TRUNC_SIZES) / sizeof(Q31_TRUNC_SIZES[0]); s++) {
        const uint32_t n = Q31_TRUNC_SIZES[s];
        q63_t result = (q63_t)0x5A5A5A5A5A5A5A5ALL;
        arm_dot_prod_q31(Q31_TRUNC_A, Q31_TRUNC_B, n, &result);
        if (result != Q31_TRUNC_DOT[s]) {
            printf("FAIL: arm_dot_prod_q31 n=%u got %lld expected %lld\n", (unsigned)n, (long long)result,
                   (long long)Q31_TRUNC_DOT[s]);
            return 1;
        }
        cases++;
    }
    return 0;
}

static unsigned check_power(void)
{
    for (unsigned s = 0; s < sizeof(Q31_TRUNC_SIZES) / sizeof(Q31_TRUNC_SIZES[0]); s++) {
        const uint32_t n = Q31_TRUNC_SIZES[s];
        q63_t result = (q63_t)0x5A5A5A5A5A5A5A5ALL;
        arm_power_q31(Q31_TRUNC_A, n, &result);
        if (result != Q31_TRUNC_POWER[s]) {
            printf("FAIL: arm_power_q31 n=%u got %lld expected %lld\n", (unsigned)n, (long long)result,
                   (long long)Q31_TRUNC_POWER[s]);
            return 1;
        }
        cases++;
    }
    return 0;
}

int main(void)
{
    regression_console_init();
    unsigned failed = check_dot() + check_power();
    if (failed) {
        printf("FAIL: %u of 2 kernels\n", failed);
        return 1;
    }
    printf("PASS: %u MVE Q31 product-truncation cases\n", cases);
    return 0;
}
