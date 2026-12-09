/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression for the zero operands of arm_atan2_f16, built with
 * the library's -ffast-math. arm_atan2_f16 has one path, plain C.
 *
 * For x < 0 and y = -0 it returned +pi: -fno-signed-zeros let Arm GNU drop
 * the signbit(y) test. The cases of run_fast_math_atan2_f16_zero.py:
 *  - (+-0, x < 0) gives +-PIF16 exactly, for x from the smallest subnormal
 *    to the largest finite value;
 *  - (+-0, +-0) returns ARM_MATH_NANINF and leaves the output untouched;
 *  - (+-1.25, +-0) gives +-PI16HALF.
 * Float16 values are handled as bits.
 */
#include "ARMCM55.h"
#include "dsp/fast_math_functions_f16.h"
#include <stdio.h>
#include <string.h>

#include "atan2_f16_zero_cases.h"

#define CANARY 0x5A5AU

extern void regression_console_init(void);

static float16_t from_bits(uint16_t bits)
{
    float16_t value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint16_t bits_of(float16_t value)
{
    uint16_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

int main(void)
{
    unsigned failures = 0;

    regression_console_init();
    for (uint32_t c = 0; c < AT16_CASE_COUNT; c++)
    {
        const at16_case_t *t = &AT16_CASES[c];
        float16_t out = from_bits(CANARY);
        const arm_status status = arm_atan2_f16(from_bits(t->y), from_bits(t->x), &out);
        if (status != (arm_status)t->status || bits_of(out) != t->result)
        {
            printf("FAIL: atan2_f16 (0x%04X, 0x%04X): expected %d 0x%04X, got %d 0x%04X\n", (unsigned)t->y,
                   (unsigned)t->x, (int)t->status, (unsigned)t->result, (int)status, (unsigned)bits_of(out));
            failures++;
        }
    }
    if (!failures)
    {
        printf("PASS: %u atan2_f16 zero-operand cases\n", (unsigned)AT16_CASE_COUNT);
    }
    return 0;
}
