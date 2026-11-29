/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: arm_mat_scale_q15 and arm_mat_cmplx_mult_q15 bit for
 * bit against their documentation, on the build's path (Helium, or the scalar
 * DSP-extension path when built with +nomve).
 *
 * arm_mat_scale_q15: the 2.30 product is shifted right by 15 - shift and
 * saturated to 1.15. The Helium path took vmulhq, which keeps only the high
 * 16 bits of the doubled product, and shifted that left by shift + 1, losing
 * 1 LSB at shift 0 and up to 3 at shift 1.
 *
 * arm_mat_cmplx_mult_q15: products accumulate in 34.30 with no overflow,
 * truncate to 34.15 and saturate to 1.15. The DSP-extension path summed the
 * imaginary products with __SMUADX in 32 bits, which wraps when a*d + b*c
 * reaches 2^31 (all four at -32768).
 *
 * Expected outputs come from run_mat_q15_scale_cmplx_exact.py, computed in
 * Python integers. A canary after each output catches a write past it. A
 * failing kernel is reported and the run continues with the other one.
 */
#include "ARMCM55.h"
#include "dsp/matrix_functions.h"
#include <stdio.h>
#include <string.h>

#include "mat_q15_cases.h"

#define CANARY ((q15_t)0x5A5A)

extern void regression_console_init(void);

static unsigned cases;
static q15_t dst[MAT_Q15_MAX_OUT + 1];
static q15_t scratch[MAT_Q15_MAX_SCRATCH];

static unsigned check_scale(void)
{
    for (unsigned p = 0; p < MAT_Q15_SCALE_PAIRS; p++) {
        for (unsigned z = 0; z < sizeof(MAT_Q15_SCALE_SHAPES) / sizeof(MAT_Q15_SCALE_SHAPES[0]); z++) {
            const uint16_t rows = MAT_Q15_SCALE_SHAPES[z][0], cols = MAT_Q15_SCALE_SHAPES[z][1];
            const uint32_t n = (uint32_t)rows * cols;
            arm_matrix_instance_q15 src, out;
            arm_mat_init_q15(&src, rows, cols, (q15_t *)MAT_Q15_SCALE_IN);
            arm_mat_init_q15(&out, rows, cols, dst);
            for (uint32_t i = 0; i <= n; i++) {
                dst[i] = CANARY;
            }
            arm_status status = arm_mat_scale_q15(&src, MAT_Q15_SCALE_FRACT[p], MAT_Q15_SCALE_SHIFT[p], &out);
            const q15_t *expected = &MAT_Q15_SCALE_EXPECTED[p * MAT_Q15_SCALE_COUNT];
            for (uint32_t i = 0; i < n; i++) {
                if (status != ARM_MATH_SUCCESS || dst[i] != expected[i]) {
                    printf("FAIL: arm_mat_scale_q15 %ux%u scale=%d shift=%d i=%u x=%d got %d expected %d\n",
                           rows, cols, MAT_Q15_SCALE_FRACT[p], (int)MAT_Q15_SCALE_SHIFT[p], (unsigned)i,
                           MAT_Q15_SCALE_IN[i], dst[i], expected[i]);
                    return 1;
                }
            }
            if (dst[n] != CANARY) {
                printf("FAIL: arm_mat_scale_q15 %ux%u wrote past the end\n", rows, cols);
                return 1;
            }
            cases++;
        }
    }
    return 0;
}

static unsigned check_cmplx(void)
{
    for (unsigned z = 0; z < MAT_Q15_CMPLX_CASES; z++) {
        const uint16_t m = MAT_Q15_CMPLX_SHAPES[z][0], k = MAT_Q15_CMPLX_SHAPES[z][1], n = MAT_Q15_CMPLX_SHAPES[z][2];
        arm_matrix_instance_q15 a, b, out;
        arm_mat_init_q15(&a, m, k, (q15_t *)&MAT_Q15_CMPLX_A[MAT_Q15_CMPLX_OFFSETS[z][0]]);
        arm_mat_init_q15(&b, k, n, (q15_t *)&MAT_Q15_CMPLX_B[MAT_Q15_CMPLX_OFFSETS[z][1]]);
        arm_mat_init_q15(&out, m, n, dst);
        const uint32_t count = 2U * m * n;
        for (uint32_t i = 0; i <= count; i++) {
            dst[i] = CANARY;
        }
        memset(scratch, 0, sizeof(scratch));
        arm_status status = arm_mat_cmplx_mult_q15(&a, &b, &out, scratch);
        const q15_t *expected = &MAT_Q15_CMPLX_EXPECTED[MAT_Q15_CMPLX_OFFSETS[z][2]];
        for (uint32_t i = 0; i < count; i++) {
            if (status != ARM_MATH_SUCCESS || dst[i] != expected[i]) {
                printf("FAIL: arm_mat_cmplx_mult_q15 %ux%ux%u (%s) i=%u got %d expected %d\n", m, k, n,
                       MAT_Q15_CMPLX_NAMES[z], (unsigned)i, dst[i], expected[i]);
                return 1;
            }
        }
        if (dst[count] != CANARY) {
            printf("FAIL: arm_mat_cmplx_mult_q15 %ux%ux%u wrote past the end\n", m, k, n);
            return 1;
        }
        cases++;
    }
    return 0;
}

int main(void)
{
    regression_console_init();
    unsigned failed = check_scale() + check_cmplx();
    if (failed) {
        printf("FAIL: %u of 2 kernels (%s)\n", failed, MAT_Q15_BUILD);
        return 1;
    }
    printf("PASS: %u Q15 matrix scale and complex-multiply cases (%s)\n", cases, MAT_Q15_BUILD);
    return 0;
}
