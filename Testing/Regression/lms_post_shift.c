/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dsp/filtering_functions.h"
#include <stdio.h>
#include <string.h>

#if !defined(LMS_HOST)
#if defined(ARM_MATH_DSP) != LMS_EXPECT_DSP
#error Unexpected ARM_MATH_DSP
#endif
#if defined(ARM_MATH_MVEI) != LMS_EXPECT_MVE
#error Unexpected ARM_MATH_MVEI
#endif
#endif

typedef struct {
    uint8_t norm, taps, block, post_shift;
    uint32_t offset;
} lms_case_t;

#define LMS_MAX_TAPS 8U
#define LMS_MAX_BLOCK 8U

#include "lms_post_shift_cases.h"

#if defined(LMS_HOST)
static void regression_console_init(void) {}
#else
extern void regression_console_init(void);
#endif

static unsigned failed;
static uint32_t q15_masks[2], q31_masks[2];

static void report(const char *type, unsigned i, const lms_case_t *c, const char *what, unsigned n, long got,
                   long want)
{
    if (failed < 10)
        printf("FAIL: %s %s case=%u taps=%u post_shift=%u %s=%u got=%ld expected=%ld\n", type,
               c->norm ? "norm" : "lms", i, c->taps, c->post_shift, what, n, got, want);
    ++failed;
}

static void run_q15(unsigned i, const lms_case_t *c)
{
    const q15_t *d = &Q15_DATA[c->offset];
    const q15_t *coefs = d, *state = d + c->taps, *in = state + c->taps - 1U;
    const q15_t *want_out = in + 2U * c->block, *want_err = want_out + c->block;
    q15_t ref[LMS_MAX_BLOCK], out[LMS_MAX_BLOCK], err[LMS_MAX_BLOCK];
    q15_t w[LMS_MAX_TAPS], st[LMS_MAX_TAPS + LMS_MAX_BLOCK - 1U];
    unsigned before = failed;

    memcpy(ref, in + c->block, c->block * sizeof(q15_t));
    memcpy(w, coefs, c->taps * sizeof(q15_t));
    if (c->norm) {
        arm_lms_norm_instance_q15 s;
        arm_lms_norm_init_q15(&s, c->taps, w, st, 0, c->block, c->post_shift);
        memcpy(st, state, (c->taps - 1U) * sizeof(q15_t));
        arm_lms_norm_q15(&s, in, ref, out, err, c->block);
    } else {
        arm_lms_instance_q15 s;
        arm_lms_init_q15(&s, c->taps, w, st, 0, c->block, c->post_shift);
        memcpy(st, state, (c->taps - 1U) * sizeof(q15_t));
        arm_lms_q15(&s, in, ref, out, err, c->block);
    }
    for (unsigned n = 0; n < c->block; ++n) {
        if (out[n] != want_out[n]) report("q15", i, c, "out", n, out[n], want_out[n]);
        if (err[n] != want_err[n]) report("q15", i, c, "err", n, err[n], want_err[n]);
    }
    for (unsigned n = 0; n < c->taps; ++n)
        if (w[n] != coefs[n]) report("q15", i, c, "coef", n, w[n], coefs[n]);
    if (failed != before) q15_masks[c->norm] |= 1UL << c->post_shift;
}

static void run_q31(unsigned i, const lms_case_t *c)
{
    const q31_t *d = &Q31_DATA[c->offset];
    const q31_t *coefs = d, *state = d + c->taps, *in = state + c->taps - 1U;
    const q31_t *want_out = in + 2U * c->block, *want_err = want_out + c->block;
    q31_t ref[LMS_MAX_BLOCK], out[LMS_MAX_BLOCK], err[LMS_MAX_BLOCK];
    q31_t w[LMS_MAX_TAPS], st[LMS_MAX_TAPS + LMS_MAX_BLOCK - 1U];
    unsigned before = failed;

    memcpy(ref, in + c->block, c->block * sizeof(q31_t));
    memcpy(w, coefs, c->taps * sizeof(q31_t));
    if (c->norm) {
        arm_lms_norm_instance_q31 s;
        arm_lms_norm_init_q31(&s, c->taps, w, st, 0, c->block, c->post_shift);
        memcpy(st, state, (c->taps - 1U) * sizeof(q31_t));
        arm_lms_norm_q31(&s, in, ref, out, err, c->block);
    } else {
        arm_lms_instance_q31 s;
        arm_lms_init_q31(&s, c->taps, w, st, 0, c->block, c->post_shift);
        memcpy(st, state, (c->taps - 1U) * sizeof(q31_t));
        arm_lms_q31(&s, in, ref, out, err, c->block);
    }
    for (unsigned n = 0; n < c->block; ++n) {
        if (out[n] != want_out[n]) report("q31", i, c, "out", n, (long)out[n], (long)want_out[n]);
        if (err[n] != want_err[n]) report("q31", i, c, "err", n, (long)err[n], (long)want_err[n]);
    }
    for (unsigned n = 0; n < c->taps; ++n)
        if (w[n] != coefs[n]) report("q31", i, c, "coef", n, (long)w[n], (long)coefs[n]);
    if (failed != before) q31_masks[c->norm] |= 1UL << c->post_shift;
}

int main(void)
{
    regression_console_init();
    for (unsigned i = 0; i < Q15_CASE_COUNT; ++i) run_q15(i, &Q15_CASES[i]);
    for (unsigned i = 0; i < Q31_CASE_COUNT; ++i) run_q31(i, &Q31_CASES[i]);
    if (failed) {
        printf("FAIL: post_shift masks q15 lms=0x%04lx norm=0x%04lx q31 lms=0x%08lx norm=0x%08lx\n",
               (unsigned long)q15_masks[0], (unsigned long)q15_masks[1], (unsigned long)q31_masks[0],
               (unsigned long)q31_masks[1]);
        printf("FAIL: %u LMS post-shift mismatches (%s)\n", failed, LMS_IMAGE);
    } else {
        printf("PASS: %u q15 and %u q31 LMS post-shift cases (%s)\n", (unsigned)Q15_CASE_COUNT,
               (unsigned)Q31_CASE_COUNT, LMS_IMAGE);
    }
    return failed != 0;
}
