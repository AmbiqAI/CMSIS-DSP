/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the Helium paths of arm_fir_q31, arm_fir_decimate_q31,
 * arm_fir_interpolate_q31 and arm_biquad_cascade_df1_q31 give the scalar
 * paths' results bit for bit. The scalar paths add each 2.62 product exactly
 * into a 64-bit accumulator; the Helium paths used vrmlaldavh, which keeps
 * the top 56 bits of the sum rounded at bit 8, so their outputs could differ
 * (1 * 0x7FFFFF80 through a one-tap FIR gave 1 instead of 0).
 *
 * The cases and expected outputs come from run_mve_q31_filter_exact.py,
 * which computes them in Python integers. Each case initializes an instance
 * and makes two calls on it, so the state carried between calls is checked.
 * Guard words around the output must stay untouched. A failing kernel is
 * reported and the run continues with the others, so a negative control
 * shows every kernel that fails.
 */
#include "ARMCM55.h"
#include "dsp/filtering_functions.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    uint8_t kernel; /* 0 fir, 1 decimate, 2 interpolate, 3 biquad */
    uint16_t a;     /* taps, or stages for the biquad */
    uint8_t b;      /* M, L, or postShift */
    uint32_t n;     /* blockSize of each call */
    uint32_t x, c;  /* offsets in Q31F_X and Q31F_C */
    uint32_t e, len;
} q31f_case_t;

#include "q31_filter_cases.h"

extern void regression_console_init(void);

#define GUARD 8U
#define CANARY ((q31_t)0x5A5A5A5A)
#define MAX_IO 256U

static const char *const NAMES[4] = {"arm_fir_q31", "arm_fir_decimate_q31", "arm_fir_interpolate_q31",
                                     "arm_biquad_cascade_df1_q31"};

static __attribute__((aligned(16))) q31_t coef[128];
static __attribute__((aligned(16))) q31_t state[512];
static __attribute__((aligned(16))) q31_t in[GUARD + MAX_IO + GUARD];
static __attribute__((aligned(16))) q31_t out[GUARD + MAX_IO + GUARD];

static void fill(q31_t *p, uint32_t n, q31_t v)
{
    for (uint32_t i = 0; i < n; i++) {
        p[i] = v;
    }
}

/* Returns -1 when the case passes, -2 for an invalid case, -3 for a written guard word, else the first wrong output. */
static int run_case(const q31f_case_t *t)
{
    const uint32_t ncoef = (t->kernel == 3U) ? 5U * t->a : t->a;
    if (t->kernel > 3U || 2U * t->n > MAX_IO || t->len > MAX_IO || ncoef > sizeof(coef) / sizeof(coef[0])
        || t->x + 2U * t->n > sizeof(Q31F_X) / sizeof(Q31F_X[0])
        || t->c + ncoef > sizeof(Q31F_C) / sizeof(Q31F_C[0])
        || t->e + t->len > sizeof(Q31F_EXPECTED) / sizeof(Q31F_EXPECTED[0])) {
        return -2;
    }
    memset(coef, 0, sizeof(coef));
    memcpy(coef, &Q31F_C[t->c], ncoef * sizeof(q31_t));
    fill(state, sizeof(state) / sizeof(state[0]), (q31_t)0xA5A5A5A5);
    fill(in, sizeof(in) / sizeof(in[0]), CANARY);
    memcpy(&in[GUARD], &Q31F_X[t->x], 2U * t->n * sizeof(q31_t));
    fill(out, sizeof(out) / sizeof(out[0]), CANARY);
    const q31_t *src = &in[GUARD];
    q31_t *dst = &out[GUARD];

    switch (t->kernel) {
    case 0: {
        arm_fir_instance_q31 s;
        arm_fir_init_q31(&s, t->a, coef, state, t->n);
        arm_fir_q31(&s, src, dst, t->n);
        arm_fir_q31(&s, src + t->n, dst + t->n, t->n);
        break;
    }
    case 1: {
        arm_fir_decimate_instance_q31 s;
        if (arm_fir_decimate_init_q31(&s, t->a, t->b, coef, state, t->n) != ARM_MATH_SUCCESS) {
            return -2;
        }
        arm_fir_decimate_q31(&s, src, dst, t->n);
        arm_fir_decimate_q31(&s, src + t->n, dst + t->n / t->b, t->n);
        break;
    }
    case 2: {
        arm_fir_interpolate_instance_q31 s;
        if (arm_fir_interpolate_init_q31(&s, t->b, t->a, coef, state, t->n) != ARM_MATH_SUCCESS) {
            return -2;
        }
        arm_fir_interpolate_q31(&s, src, dst, t->n);
        arm_fir_interpolate_q31(&s, src + t->n, dst + t->n * t->b, t->n);
        break;
    }
    default: {
        arm_biquad_casd_df1_inst_q31 s;
        arm_biquad_cascade_df1_init_q31(&s, (uint8_t)t->a, coef, state, (int8_t)t->b);
        arm_biquad_cascade_df1_q31(&s, src, dst, t->n);
        arm_biquad_cascade_df1_q31(&s, src + t->n, dst + t->n, t->n);
        break;
    }
    }

    for (uint32_t i = 0; i < GUARD; i++) {
        if (out[i] != CANARY || out[GUARD + t->len + i] != CANARY) {
            return -3;
        }
    }
    for (uint32_t i = 0; i < t->len; i++) {
        if (dst[i] != Q31F_EXPECTED[t->e + i]) {
            return (int)i;
        }
    }
    return -1;
}

int main(void)
{
    unsigned passed = 0, failed_cases[4] = {0}, total[4] = {0};
    regression_console_init();
    for (unsigned i = 0; i < sizeof(Q31F_CASES) / sizeof(Q31F_CASES[0]); i++) {
        const q31f_case_t *t = &Q31F_CASES[i];
        const unsigned k = t->kernel < 4U ? t->kernel : 3U;
        int bad = run_case(t);
        total[k]++;
        if (bad == -1) {
            passed++;
            continue;
        }
        if (failed_cases[k]++ != 0U) {
            continue;
        }
        if (bad == -2) {
            printf("FAIL: %s case %u is invalid\n", NAMES[k], i);
        } else if (bad == -3) {
            printf("FAIL: %s a=%u b=%u n=%lu wrote outside its output\n", NAMES[k], t->a, t->b, (unsigned long)t->n);
        } else {
            printf("FAIL: %s a=%u b=%u n=%lu output %d got %ld expected %ld\n", NAMES[k], t->a, t->b,
                   (unsigned long)t->n, bad, (long)out[GUARD + (unsigned)bad],
                   (long)Q31F_EXPECTED[t->e + (unsigned)bad]);
        }
    }
    unsigned failed_kernels = 0;
    for (unsigned k = 0; k < 4U; k++) {
        if (failed_cases[k] != 0U) {
            printf("FAIL: %s %u of %u cases\n", NAMES[k], failed_cases[k], total[k]);
            failed_kernels++;
        }
    }
    if (failed_kernels != 0U) {
        printf("FAIL: %u of 4 kernels\n", failed_kernels);
        return 1;
    }
    printf("PASS: %u Q31 filter exactness cases (%s)\n", passed, Q31F_IMAGE);
    return 0;
}
