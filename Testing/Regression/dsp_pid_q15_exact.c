/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dsp/controller_functions.h"
#include "regression_checks.h"
#include <stdio.h>

#if defined(ARM_MATH_DSP) != PID_EXPECT_DSP
#error Unexpected PID implementation
#endif

typedef struct {
    q15_t gains[3], state[3], input[5], output[5], states[5][3];
} pid_case_t;

#include "pid_q15_cases.h"

extern void regression_console_init(void);

int main(void)
{
    unsigned failed = 0;
    regression_console_init();
    for (unsigned i = 0; i < PID_CASE_COUNT; ++i) {
        const pid_case_t *c = &PID_CASES[i];
        arm_pid_instance_q15 s = {0};
        s.A0 = c->gains[0];
#if defined(ARM_MATH_DSP)
#if defined(ARM_MATH_BIG_ENDIAN)
        s.A1 = (q31_t)(((uint32_t)(uint16_t)c->gains[1] << 16) | (uint16_t)c->gains[2]);
#else
        s.A1 = (q31_t)(((uint32_t)(uint16_t)c->gains[2] << 16) | (uint16_t)c->gains[1]);
#endif
#else
        s.A1 = c->gains[1];
        s.A2 = c->gains[2];
#endif
        for (unsigned j = 0; j < 3; ++j) s.state[j] = c->state[j];
        for (unsigned n = 0; n < 5; ++n) {
            if (n == 4) {
                arm_pid_reset_q15(&s);
                for (unsigned j = 0; j < 3; ++j) {
                    if (s.state[j] != 0) {
                        printf("FAIL: reset case=%u state=%u got=%d\n", i, j, s.state[j]);
                        ++failed;
                    }
                }
            }
            q15_t y = arm_pid_q15(&s, c->input[n]);
            if (y != c->output[n]) {
                if (failed < 10) printf("FAIL: case=%u call=%u got=%d expected=%d\n", i, n, y, c->output[n]);
                ++failed;
            }
            for (unsigned j = 0; j < 3; ++j) {
                if (s.state[j] != c->states[n][j]) {
                    if (failed < 10) printf("FAIL: case=%u call=%u state=%u got=%d expected=%d\n",
                                            i, n, j, s.state[j], c->states[n][j]);
                    ++failed;
                }
            }
        }
    }
    if (failed) printf("FAIL: PID Q15 exactness (%s)\n", PID_EXPECT_DSP ? "dsp" : "plain C");
    else printf("PASS: %u PID Q15 exactness cases (%s)\n", (unsigned)PID_CASE_COUNT,
                PID_EXPECT_DSP ? "dsp" : "plain C");
    return 0;
}
