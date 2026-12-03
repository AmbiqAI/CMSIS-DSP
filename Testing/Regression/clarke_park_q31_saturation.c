/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dsp/controller_functions.h"
#include "regression_checks.h"
#include <stdio.h>
#include "clarke_park_cases.h"

extern void regression_console_init(void);

int main(void)
{
    const char *names[] = {"arm_clarke_q31", "arm_inv_clarke_q31", "arm_park_q31", "arm_inv_park_q31"};
    unsigned failures[4] = {0, 0, 0, 0};
    regression_console_init();
    for (unsigned i = 0; i < CASE_COUNT; ++i) {
        const transform_case *c = &CASES[i];
        q31_t out[8];
        arm_clarke_q31(c->a, c->b, &out[0], &out[1]);
        arm_inv_clarke_q31(c->a, c->b, &out[2], &out[3]);
        arm_park_q31(c->a, c->b, &out[4], &out[5], c->sine, c->cosine);
        arm_inv_park_q31(c->a, c->b, &out[6], &out[7], c->sine, c->cosine);
        for (unsigned k = 0; k < 4; ++k) {
            if (out[2 * k] != c->expected[2 * k] || out[2 * k + 1] != c->expected[2 * k + 1]) {
                if (failures[k]++ == 0) {
                    printf("FAIL: %s case %u: a=%ld b=%ld sine=%ld cosine=%ld got %ld,%ld expected %ld,%ld\n",
                           names[k], i, (long)c->a, (long)c->b, (long)c->sine, (long)c->cosine,
                           (long)out[2 * k], (long)out[2 * k + 1],
                           (long)c->expected[2 * k], (long)c->expected[2 * k + 1]);
                }
            }
        }
    }
    if (failures[0] || failures[1] || failures[2] || failures[3]) {
        return 1;
    }
    printf("PASS: %u Q31 Clarke and Park cases\n", 4 * CASE_COUNT);
    return 0;
}
