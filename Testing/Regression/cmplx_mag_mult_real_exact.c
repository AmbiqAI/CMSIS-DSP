/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Corstone-300 regression: arm_cmplx_mult_real_q31, arm_cmplx_mag_squared_q15,
 * arm_cmplx_mag_squared_q31 and arm_cmplx_mag_fast_q15 bit for bit against
 * the plain C definitions, on the build's path (Helium, or the scalar
 * DSP-extension path).
 *
 * Expected outputs come from run_cmplx_mag_mult_real_exact.py, computed in
 * Python integers, for prefixes of several input sets. Two sweeps run every
 * real part from -32768 to 32767 through the Q15 kernels, with the imaginary
 * part equal to it and zero; 2 * re^2 reaches every square-root input from 0
 * to 16384. A canary after each output catches a write past it. A failing
 * kernel is reported and the run continues with the next one.
 */
#include "dsp/complex_math_functions.h"
#include <stdio.h>

#include "cmplx_exact_cases.h"

#define CANARY_Q15 ((q15_t)0x5A5A)
#define CANARY_Q31 ((q31_t)0x5A5A5A5A)
#define SWEEP_BLOCK 256U

extern void regression_console_init(void);

static unsigned cases;
static q15_t dst15[2U * CMPLX_MAX_N + 1U];
static q31_t dst31[2U * CMPLX_MAX_N + 1U];
static q15_t sweep_in[2U * SWEEP_BLOCK];

typedef void (*kernel_q15)(const q15_t *, q15_t *, uint32_t);

static int check_q15(const char *name, q15_t *out, const q15_t *expected, uint32_t count, const char *set,
                     uint32_t n)
{
    for (uint32_t i = 0; i < count; i++) {
        if (out[i] != expected[i]) {
            printf("FAIL: %s %s n=%u i=%u got %d expected %d\n", name, set, (unsigned)n, (unsigned)i, out[i],
                   expected[i]);
            return 1;
        }
    }
    if (out[count] != CANARY_Q15) {
        printf("FAIL: %s %s n=%u wrote past the end\n", name, set, (unsigned)n);
        return 1;
    }
    return 0;
}

static int check_q31(const char *name, const q31_t *out, const q31_t *expected, uint32_t count, const char *set,
                     uint32_t n)
{
    for (uint32_t i = 0; i < count; i++) {
        if (out[i] != expected[i]) {
            printf("FAIL: %s %s n=%u i=%u got %ld expected %ld\n", name, set, (unsigned)n, (unsigned)i,
                   (long)out[i], (long)expected[i]);
            return 1;
        }
    }
    if (out[count] != CANARY_Q31) {
        printf("FAIL: %s %s n=%u wrote past the end\n", name, set, (unsigned)n);
        return 1;
    }
    return 0;
}

static unsigned run_mult_real_q31(void)
{
    for (unsigned s = 0; s < CMPLX_SETS; s++) {
        for (unsigned l = 0; l < CMPLX_LENGTHS; l++) {
            const uint32_t n = CMPLX_LENGTH[l];
            for (uint32_t i = 0; i <= 2U * n; i++) {
                dst31[i] = CANARY_Q31;
            }
            arm_cmplx_mult_real_q31(CMPLX_Q31_CMPLX[s], CMPLX_Q31_REAL[s], dst31, n);
            if (check_q31("arm_cmplx_mult_real_q31", dst31, CMPLX_Q31_MULT_REAL[s], 2U * n, CMPLX_SET_NAME[s], n)) {
                return 1;
            }
            cases++;
        }
    }
    return 0;
}

static unsigned run_mag_squared_q31(void)
{
    for (unsigned s = 0; s < CMPLX_SETS; s++) {
        for (unsigned l = 0; l < CMPLX_LENGTHS; l++) {
            const uint32_t n = CMPLX_LENGTH[l];
            for (uint32_t i = 0; i <= n; i++) {
                dst31[i] = CANARY_Q31;
            }
            arm_cmplx_mag_squared_q31(CMPLX_Q31_CMPLX[s], dst31, n);
            if (check_q31("arm_cmplx_mag_squared_q31", dst31, CMPLX_Q31_MAG_SQUARED[s], n, CMPLX_SET_NAME[s], n)) {
                return 1;
            }
            cases++;
        }
    }
    return 0;
}

static q15_t sweep_reference(int square_root, q15_t re, q15_t im)
{
    const int32_t index = (int32_t)((((int64_t)re * re) + ((int64_t)im * im)) >> 17);
    return square_root ? CMPLX_SQRT_Q15[index] : (q15_t)index;
}

/* Every real part, im = re (imag_mode 1) or im = 0 (imag_mode 0), in blocks of SWEEP_BLOCK. */
static int sweep_q15(const char *name, kernel_q15 kernel, int square_root, int imag_mode)
{
    const char *set = imag_mode ? "sweep_im_eq_re" : "sweep_im_zero";
    for (int32_t base = -32768; base < 32768; base += (int32_t)SWEEP_BLOCK) {
        for (uint32_t i = 0; i < SWEEP_BLOCK; i++) {
            const q15_t re = (q15_t)(base + (int32_t)i);
            sweep_in[2U * i] = re;
            sweep_in[2U * i + 1U] = imag_mode ? re : 0;
        }
        for (uint32_t i = 0; i <= SWEEP_BLOCK; i++) {
            dst15[i] = CANARY_Q15;
        }
        kernel(sweep_in, dst15, SWEEP_BLOCK);
        for (uint32_t i = 0; i < SWEEP_BLOCK; i++) {
            const q15_t expected = sweep_reference(square_root, sweep_in[2U * i], sweep_in[2U * i + 1U]);
            if (dst15[i] != expected) {
                printf("FAIL: %s %s re=%d im=%d got %d expected %d\n", name, set, sweep_in[2U * i],
                       sweep_in[2U * i + 1U], dst15[i], expected);
                return 1;
            }
        }
        if (dst15[SWEEP_BLOCK] != CANARY_Q15) {
            printf("FAIL: %s %s wrote past the end\n", name, set);
            return 1;
        }
    }
    cases++;
    return 0;
}

static unsigned run_q15(const char *name, kernel_q15 kernel, const q15_t (*expected)[CMPLX_MAX_N], int square_root)
{
    for (unsigned s = 0; s < CMPLX_SETS; s++) {
        for (unsigned l = 0; l < CMPLX_LENGTHS; l++) {
            const uint32_t n = CMPLX_LENGTH[l];
            for (uint32_t i = 0; i <= n; i++) {
                dst15[i] = CANARY_Q15;
            }
            kernel(CMPLX_Q15_IN[s], dst15, n);
            if (check_q15(name, dst15, expected[s], n, CMPLX_SET_NAME[s], n)) {
                return 1;
            }
            cases++;
        }
    }
    if (sweep_q15(name, kernel, square_root, 1) || sweep_q15(name, kernel, square_root, 0)) {
        return 1;
    }
    return 0;
}

int main(void)
{
    regression_console_init();
    unsigned failed = run_mult_real_q31();
    failed += run_mag_squared_q31();
    failed += run_q15("arm_cmplx_mag_squared_q15", arm_cmplx_mag_squared_q15, CMPLX_Q15_MAG_SQUARED, 0);
    failed += run_q15("arm_cmplx_mag_fast_q15", arm_cmplx_mag_fast_q15, CMPLX_Q15_MAG_FAST, 1);
    if (failed) {
        printf("FAIL: %u of 4 kernels (%s)\n", failed, CMPLX_BUILD);
        return 1;
    }
    printf("PASS: %u ComplexMath exact cases (%s)\n", cases, CMPLX_BUILD);
    return 0;
}
