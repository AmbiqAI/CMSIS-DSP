/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ARMCM55.h"
#include "dsp/controller_functions.h"
#include "regression_checks.h"
#include <stdio.h>

typedef struct {
    q31_t theta, sine, cosine;
} sin_cos_case_t;

#include "sin_cos_q31_cases.h"

extern void regression_console_init(void);

int main(void)
{
    unsigned failed = 0, reported[2] = {0, 0};
    const unsigned count = sizeof(CASES) / sizeof(CASES[0]);
    regression_console_init();
    for (unsigned i = 0; i < count; ++i) {
        q31_t sine, cosine;
        uint32_t index = (uint32_t)CASES[i].theta >> 23;
        arm_sin_cos_q31(CASES[i].theta, &sine, &cosine);
        if (sine != CASES[i].sine || cosine != CASES[i].cosine) {
            unsigned overflow = (index == 383U || index == 384U);
            if (reported[overflow]++ < 20U) {
                printf("FAIL: %s theta=0x%08lx sin=%ld expected=%ld cos=%ld expected=%ld\n",
                       overflow ? "overflow" : "other",
                       (unsigned long)(uint32_t)CASES[i].theta, (long)sine, (long)CASES[i].sine,
                       (long)cosine, (long)CASES[i].cosine);
            }
            ++failed;
        }
    }
    if (failed) {
        printf("FAIL: %u of %u sin_cos_q31 cases (%s)\n", failed, count, SIN_COS_IMAGE);
        return 1;
    }
    printf("PASS: %u sin_cos_q31 cases (%s)\n", count, SIN_COS_IMAGE);
    return 0;
}
