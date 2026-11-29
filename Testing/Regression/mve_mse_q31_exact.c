/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the Helium arm_mse_q31 returns the scalar path's
 * result bit for bit. Per element the scalar path forms
 * d = __QSUB(a >> 1, b >> 1), adds (d * d) >> 14 into a 64-bit sum and
 * returns (q31_t)((sum / blockSize) >> 15). The Helium path accumulated with
 * vrmlaldavhaq, which rounds the running sum at bit 8, and shifted by 21:
 * its result could differ in the last bit.
 *
 * The cases and their expected results come from run_mve_mse_q31_exact.py,
 * which computes them from the scalar formula in Python integers. Every case
 * is checked; each failure is reported, so a negative control lists them all.
 */
#include "ARMCM55.h"
#include "dsp/statistics_functions.h"
#include <stdio.h>

#include "mse_q31_cases.h"

extern void regression_console_init(void);

int main(void)
{
    regression_console_init();
    const unsigned total = sizeof(MSE_Q31_CASES) / sizeof(MSE_Q31_CASES[0]);
    unsigned failed = 0;
    for (unsigned c = 0; c < total; c++) {
        const mse_q31_case_t *t = &MSE_Q31_CASES[c];
        q31_t result = (q31_t)0x5A5A5A5A;
        arm_mse_q31(&MSE_Q31_A[t->offset], &MSE_Q31_B[t->offset], t->n, &result);
        if (result != t->expected) {
            printf("FAIL: %s n=%u got %ld expected %ld\n", t->name, (unsigned)t->n, (long)result,
                   (long)t->expected);
            failed++;
        }
    }
    if (failed) {
        printf("FAIL: %u of %u arm_mse_q31 cases\n", failed, total);
        return 1;
    }
    printf("PASS: %u arm_mse_q31 cases bit-exact\n", total);
    return 0;
}
