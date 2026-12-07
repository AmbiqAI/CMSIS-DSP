/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression for arm_weighted_average_f16. Built for Helium and
 * for the plain C path; both images must pass.
 *
 * The Helium loop loaded eight values and weights but advanced its pointers
 * by four, so from blockSize 8 it summed some elements twice and others not
 * at all.
 *
 * The values and weights of run_mve_weighted_average_f16.py are small
 * integers whose products and sums are exact in float16 in any order, so
 * every path must return the float16 nearest to the exact quotient, which
 * the runner computes. Each block is followed by values that would change
 * the result if a path read them. Float16 values are handled as bits: under
 * -mcpu=cortex-m55+nomve Arm GNU 14.3.1 cannot run scalar float16 code, so
 * the kernel is called through a wrapper built with the kernel's flags.
 */
#include "ARMCM55.h"
#include "dsp/support_functions_f16.h"
#include <stdio.h>
#include <string.h>

#if defined(WA16_CALLER)
/* Second object of each image, built with the kernel's flags. */
uint16_t wa16_weighted_average(const uint16_t *in, const uint16_t *weights, uint32_t blockSize)
{
    float16_t result = arm_weighted_average_f16((const float16_t *)(const void *)in,
                                                (const float16_t *)(const void *)weights, blockSize);
    uint16_t bits;
    memcpy(&bits, &result, sizeof(bits));
    return bits;
}
#else

#include "weighted_average_f16_cases.h"

#define REPORT_LIMIT 12U

#if defined(ARM_MATH_MVE_FLOAT16)
#define IMAGE "helium"
#else
#define IMAGE "scalar"
#endif

extern void regression_console_init(void);
uint16_t wa16_weighted_average(const uint16_t *in, const uint16_t *weights, uint32_t blockSize);

int main(void)
{
    unsigned failures = 0;

    regression_console_init();
    for (uint32_t c = 0; c < WA16_CASE_COUNT; c++)
    {
        const wa16_case_t *t = &WA16_CASES[c];
        const uint16_t got = wa16_weighted_average(&WA16_VALUES[t->offset], &WA16_WEIGHTS[t->offset], t->n);
        if (got != t->expected)
        {
            if (failures < REPORT_LIMIT)
            {
                printf("  case %s: 0x%04X, expected 0x%04X\n", t->name, (unsigned)got, (unsigned)t->expected);
            }
            failures++;
        }
    }
    if (failures)
    {
        printf("FAIL: arm_weighted_average_f16 %u of %u cases\n", failures, (unsigned)WA16_CASE_COUNT);
    }
    else
    {
        printf("PASS: %u weighted average cases (" IMAGE ")\n", (unsigned)WA16_CASE_COUNT);
    }
    return 0;
}
#endif
