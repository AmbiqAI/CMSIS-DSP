/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the Helium arm_mat_mult_q31, arm_mat_mult_opt_q31 and
 * arm_mat_cmplx_mult_q31 give their scalar paths' result bit for bit: the
 * exact 64-bit sum of products (wrapping on overflow) shifted right by 31,
 * truncated to 1.31 for the real products and saturated for the complex one.
 *
 * The Helium real products accumulated with vrmlaldavhq, which rounds the sum
 * at bit 8, and shifted by 23, so a sum whose bits 7..30 are all ones gave one
 * more than the scalar path (-1 * 1 gave 0, not -1). The Helium complex 2x2,
 * 3x3 and 4x4 routines stored (q31_t)(acc >> 31) and wrapped where the scalar
 * path and the generic Helium path saturate.
 *
 * The shapes and expected results come from run_mve_mat_q31_products.py,
 * which computes them in Python integers. Every shape runs with small values
 * (sums near zero, where the rounding differed), with the extremes (sums that
 * wrap or saturate) and with random values. Each output is followed by a
 * canary. A failing kernel is reported and the run continues with the others,
 * so a negative control shows every kernel that fails.
 */
#include "ARMCM55.h"
#include "dsp/matrix_functions.h"
#include <stdio.h>

#include "mat_q31_cases.h"

#define CANARY ((q31_t)0x5A5A5A5A)

extern void regression_console_init(void);

static q31_t out[MAT_Q31_MAX_OUT + 1];
static q31_t state[MAT_Q31_MAX_STATE];
static unsigned cases;

typedef enum { MULT, MULT_OPT, CMPLX } kernel_id;

static unsigned check(kernel_id kernel, const char *name, const mat_q31_case *list, unsigned count,
                      const q31_t *a_pool, const q31_t *b_pool, const q31_t *expected_pool, unsigned dim)
{
    for (unsigned i = 0; i < count; i++) {
        const mat_q31_case *c = &list[i];
        const uint32_t outs = (uint32_t)c->rows * c->cols * dim;
        arm_matrix_instance_q31 a = {c->rows, c->inner, (q31_t *)&a_pool[c->a]};
        arm_matrix_instance_q31 b = {c->inner, c->cols, (q31_t *)&b_pool[c->b]};
        arm_matrix_instance_q31 d = {c->rows, c->cols, out};
        for (uint32_t j = 0; j <= outs; j++) {
            out[j] = CANARY;
        }
        arm_status status = kernel == MULT ? arm_mat_mult_q31(&a, &b, &d)
                          : kernel == MULT_OPT ? arm_mat_mult_opt_q31(&a, &b, &d, state)
                          : arm_mat_cmplx_mult_q31(&a, &b, &d);
        if (status != ARM_MATH_SUCCESS) {
            printf("FAIL: %s %ux%ux%u %s: status %d\n", name, c->rows, c->inner, c->cols, c->kind, (int)status);
            return 1;
        }
        for (uint32_t j = 0; j < outs; j++) {
            if (out[j] != expected_pool[c->expected + j]) {
                printf("FAIL: %s %ux%ux%u %s: element %u got %ld expected %ld\n", name, c->rows, c->inner,
                       c->cols, c->kind, (unsigned)j, (long)out[j], (long)expected_pool[c->expected + j]);
                return 1;
            }
        }
        if (out[outs] != CANARY) {
            printf("FAIL: %s %ux%ux%u %s: wrote past the output\n", name, c->rows, c->inner, c->cols, c->kind);
            return 1;
        }
        cases++;
    }
    return 0;
}

int main(void)
{
    regression_console_init();
    unsigned failed = 0;
    failed += check(MULT, "arm_mat_mult_q31", MAT_Q31_REAL, MAT_Q31_REAL_COUNT, MAT_Q31_REAL_A, MAT_Q31_REAL_B,
                    MAT_Q31_REAL_EXPECTED, 1);
    failed += check(MULT_OPT, "arm_mat_mult_opt_q31", MAT_Q31_REAL, MAT_Q31_REAL_COUNT, MAT_Q31_REAL_A,
                    MAT_Q31_REAL_B, MAT_Q31_REAL_EXPECTED, 1);
    failed += check(CMPLX, "arm_mat_cmplx_mult_q31", MAT_Q31_CMPLX, MAT_Q31_CMPLX_COUNT, MAT_Q31_CMPLX_A,
                    MAT_Q31_CMPLX_B, MAT_Q31_CMPLX_EXPECTED, 2);
    if (failed) {
        printf("FAIL: %u of 3 kernels\n", failed);
        return 1;
    }
    printf("PASS: %u MVE Q31 matrix-product cases\n", cases);
    return 0;
}
