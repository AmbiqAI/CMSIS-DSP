/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the state arm_biquad_cascade_df1_f32 and
 * arm_biquad_cascade_df1_f16 carry from one call to the next. The Helium
 * kernels stored 0 as x[n-2] after a 1-sample call instead of the previous
 * call's last input, so a stream fed one sample per call lost the b2 term
 * of every stage.
 *
 * The cases, inputs, coefficients and double-precision reference outputs
 * come from run_mve_biquad_df1_float_state.py. Each case filters one stream
 * through 1-3 stages, cut into calls of the sizes its split lists. After
 * every call, bit for bit:
 *   - stage 0 holds the last two inputs given so far as x[n-1], x[n-2];
 *   - a 1-sample call moved every stage's x[n-1] to x[n-2] and y[n-1] to
 *     y[n-2];
 *   - every later stage holds the previous stage's y[n-1], y[n-2] as its
 *     x[n-1], x[n-2] (its input is that stage's output);
 *   - the last stage holds the last two outputs written as y[n-1], y[n-2];
 *   - a zero-length call changed no state word;
 *   - nothing but the blockSize outputs of the call and the 4 * numStages
 *     state words was written.
 * At the end of the stream the output is compared with the reference and
 * with the one-block output of the same image, within the bounds of Arm's
 * BIQUADF32 and BIQUADF16 suites (BQ_*_SNR_RATIO, BQ_*_ABS, BQ_*_REL).
 * Every failing case is reported and the run continues.
 */
#include "ARMCM55.h"
#include "dsp/filtering_functions.h"
#include "dsp/filtering_functions_f16.h"
#include "regression_checks.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(ARM_MATH_MVEF) && defined(ARM_MATH_MVE_FLOAT16) && !defined(ARM_MATH_AUTOVECTORIZE)
#define BQ_HAVE_MVE 1
#else
#define BQ_HAVE_MVE 0
#endif
#if defined(ARM_FLOAT16_SUPPORTED)
#define BQ_HAVE_F16 1
#else
#define BQ_HAVE_F16 0
#endif
/* The runner states which kernel paths each image has; a build that selects others must not pass for them. */
#if BQ_HAVE_MVE != BQ_EXPECT_MVE || BQ_HAVE_F16 != BQ_EXPECT_F16
#error The image does not build the kernel paths the runner expects.
#endif

typedef struct {
    const char *name;
    uint16_t first, count; /* calls in BQ_SPLIT_SIZES */
} bq_split_t;

typedef struct {
    uint8_t type; /* 0 f32, 1 f16 */
    uint8_t set, stages, split;
    uint16_t ref; /* offset in BQ_REF */
} bq_case_t;

#include "biquad_df1_float_cases.h"

extern void regression_console_init(void);

#define GUARD 8U
#define CANARY 0x5A
#define COEF_WORDS (5U * BQ_MAX_STAGES)
#define STATE_WORDS (4U * BQ_MAX_STAGES)
#define STATE_TOTAL (GUARD + STATE_WORDS + GUARD)
#define OUT_WORDS (GUARD + BQ_N + GUARD)
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

enum { BQ_STATE = 1U, BQ_STREAM = 2U, BQ_GUARD = 4U, BQ_INVALID = 8U };

typedef struct {
    const char *name;
    uint32_t elem;      /* bytes per sample */
    const void *x, *c;  /* bit patterns of the stream and of the coefficient sets */
    void *coef, *in, *out, *state;
    void (*init)(uint8_t stages);
    void (*run)(const void *src, void *dst, uint32_t n);
    double (*value)(const void *p);
    int (*nonfinite)(const void *p);
    double (*allowed)(double got, double ref);
    double snr_ratio;
} bq_kernel_t;

typedef struct {
    const char *what;
    uint32_t stage, got, want;
} bq_mismatch_t;

static arm_biquad_casd_df1_inst_f32 inst32;
static __attribute__((aligned(16))) float32_t coef32[COEF_WORDS], in32[BQ_N], out32[OUT_WORDS], state32[STATE_TOTAL];
#if BQ_HAVE_MVE
static __attribute__((aligned(16))) arm_biquad_mod_coef_f32 mod32[BQ_MAX_STAGES];
#endif
#if BQ_HAVE_F16
static arm_biquad_casd_df1_inst_f16 inst16;
static __attribute__((aligned(16))) float16_t coef16[COEF_WORDS], in16[BQ_N], out16[OUT_WORDS], state16[STATE_TOTAL];
#if BQ_HAVE_MVE
static __attribute__((aligned(16))) arm_biquad_mod_coef_f16 mod16[BQ_MAX_STAGES];
#endif
#endif
static uint32_t shadow[OUT_WORDS], before[STATE_WORDS];
static double whole[BQ_N];
static int whole_type = -1, whole_set, whole_stages;
static double worst_error[2], lowest_snr[2] = {1.0e300, 1.0e300};

static void init_f32(uint8_t stages)
{
#if BQ_HAVE_MVE
    arm_biquad_cascade_df1_mve_init_f32(&inst32, stages, coef32, mod32, &state32[GUARD]);
#else
    arm_biquad_cascade_df1_init_f32(&inst32, stages, coef32, &state32[GUARD]);
#endif
}

static void run_f32(const void *src, void *dst, uint32_t n)
{
    arm_biquad_cascade_df1_f32(&inst32, (const float32_t *)src, (float32_t *)dst, n);
}

static double value_f32(const void *p)
{
    float32_t v;
    memcpy(&v, p, sizeof(v));
    return (double)v;
}

/* BIQUADF32.cpp: ASSERT_REL_ERROR, |a - b| / ((|a| + |b|) / 2) <= REL_ERROR. */
static double allowed_f32(double got, double ref)
{
    return BQ_F32_ABS + BQ_F32_REL * (fabs(got) + fabs(ref)) / 2.0;
}

#if BQ_HAVE_F16
static void init_f16(uint8_t stages)
{
#if BQ_HAVE_MVE
    arm_biquad_cascade_df1_mve_init_f16(&inst16, stages, coef16, mod16, &state16[GUARD]);
#else
    arm_biquad_cascade_df1_init_f16(&inst16, stages, coef16, &state16[GUARD]);
#endif
}

static void run_f16(const void *src, void *dst, uint32_t n)
{
    arm_biquad_cascade_df1_f16(&inst16, (const float16_t *)src, (float16_t *)dst, n);
}

static double value_f16(const void *p)
{
    float16_t v;
    memcpy(&v, p, sizeof(v));
    return (double)v;
}

/* BIQUADF16.cpp: ASSERT_CLOSE_ERROR, |a - b| <= ABS_ERROR + REL_ERROR * |b|; the smaller magnitude is used. */
static double allowed_f16(double got, double ref)
{
    const double a = fabs(got), b = fabs(ref);
    return BQ_F16_ABS + BQ_F16_REL * (a < b ? a : b);
}
#endif

/* Indexed by the case's type; an image without float16 has no second entry, and a case that names it fails. */
static const bq_kernel_t KERNELS[] = {
    {"arm_biquad_cascade_df1_f32", sizeof(float32_t), BQ_X_F32, BQ_C_F32, coef32, in32, out32, state32,
     init_f32, run_f32, value_f32, regression_nonfinite_f32, allowed_f32, BQ_F32_SNR_RATIO},
#if BQ_HAVE_F16
    {"arm_biquad_cascade_df1_f16", sizeof(float16_t), BQ_X_F16, BQ_C_F16, coef16, in16, out16, state16,
     init_f16, run_f16, value_f16, regression_nonfinite_f16, allowed_f16, BQ_F16_SNR_RATIO},
#endif
};

static const unsigned char *word(const void *base, uint32_t index, uint32_t elem)
{
    return (const unsigned char *)base + (size_t)index * elem;
}

static uint32_t word_bits(const void *base, uint32_t index, uint32_t elem)
{
    uint32_t bits = 0;
    memcpy(&bits, word(base, index, elem), elem);
    return bits;
}

static int all_canary(const void *base, uint32_t first, uint32_t count, uint32_t elem)
{
    const unsigned char *p = word(base, first, elem);
    for (size_t i = 0; i < (size_t)count * elem; i++) {
        if (p[i] != CANARY) {
            return 0;
        }
    }
    return 1;
}

static void expect(bq_mismatch_t *m, const char *what, uint32_t stage, uint32_t got, uint32_t want)
{
    if (m->what == NULL && got != want) {
        m->what = what;
        m->stage = stage;
        m->got = got;
        m->want = want;
    }
}

static void fail(const bq_kernel_t *k, const bq_case_t *t, const char *check)
{
    printf("FAIL: %s set=%u stages=%u split=%s %s: ", k->name, t->set, t->stages,
           t->split < COUNT(BQ_SPLITS) ? BQ_SPLITS[t->split].name : "?", check);
}

/* Compares the BQ_N outputs at dst with ref. Returns 0 when they agree within the kernel's bounds. */
static int stream_differs(const bq_kernel_t *k, const bq_case_t *t, const void *dst, const double *ref,
                          const char *ref_name, int record)
{
    double signal = 0.0, error = 0.0, worst = 0.0;
    uint32_t at = 0;
    for (uint32_t i = 0; i < BQ_N; i++) {
        const unsigned char *p = word(dst, i, k->elem);
        if (k->nonfinite(p)) {
            fail(k, t, "stream");
            printf("output %lu is not finite\n", (unsigned long)i);
            return 1;
        }
        const double got = k->value(p), err = fabs(got - ref[i]), allowed = k->allowed(got, ref[i]);
        const double ratio = allowed > 0.0 ? err / allowed : (err > 0.0 ? 1.0e300 : 0.0);
        if (ratio > worst) {
            worst = ratio;
            at = i;
        }
        signal += ref[i] * ref[i];
        error += err * err;
    }
    if (!(worst <= 1.0) || (error > 0.0 && !(signal >= error * k->snr_ratio))) {
        fail(k, t, "stream");
        printf("output %lu is %.9g, %s gives %.9g, %.3g times the error bound; SNR %.1f dB, bound %.1f dB\n",
               (unsigned long)at, k->value(word(dst, at, k->elem)), ref_name, ref[at], worst,
               10.0 * log10(signal / error), 10.0 * log10(k->snr_ratio));
        return 1;
    }
    if (record) {
        if (worst > worst_error[t->type]) {
            worst_error[t->type] = worst;
        }
        if (error > 0.0 && signal / error < lowest_snr[t->type]) {
            lowest_snr[t->type] = signal / error;
        }
    }
    return 0;
}

/* Returns the BQ_* checks the case failed, 0 when it passed. */
static unsigned run_case(const bq_kernel_t *k, const bq_case_t *t)
{
    const uint32_t e = k->elem, stages = t->stages, state_words = 4U * t->stages;
    unsigned result = 0;

    if (stages == 0U || stages > BQ_MAX_STAGES || t->set >= BQ_SETS || t->split >= COUNT(BQ_SPLITS)
        || (size_t)t->ref + BQ_N > COUNT(BQ_REF)
        || (size_t)BQ_SPLITS[t->split].first + BQ_SPLITS[t->split].count > COUNT(BQ_SPLIT_SIZES)) {
        fail(k, t, "invalid");
        printf("case out of range\n");
        return BQ_INVALID;
    }
    const bq_split_t *split = &BQ_SPLITS[t->split];
    const uint8_t *calls = &BQ_SPLIT_SIZES[split->first];
    const void *state = word(k->state, GUARD, e);
    unsigned char *dst = (unsigned char *)k->out + (size_t)GUARD * e;

    memset(k->coef, 0, COEF_WORDS * e);
    memcpy(k->coef, word(k->c, t->set * COEF_WORDS, e), 5U * stages * e);
    memcpy(k->in, k->x, BQ_N * e);
    memset(k->out, CANARY, OUT_WORDS * e);
    memset(shadow, CANARY, OUT_WORDS * e);
    memset(k->state, CANARY, STATE_TOTAL * e);
    k->init((uint8_t)stages);
    for (uint32_t i = 0; i < state_words; i++) {
        if (word_bits(state, i, e) != 0U) {
            fail(k, t, "state");
            printf("word %lu is not zero after init\n", (unsigned long)i);
            return BQ_STATE;
        }
    }

    uint32_t pos = 0;
    for (uint32_t c = 0; c < split->count; c++) {
        const uint32_t n = calls[c], last = state_words - 4U;
        bq_mismatch_t m = {NULL, 0U, 0U, 0U};
        if (n > BQ_N - pos) {
            fail(k, t, "invalid");
            printf("call %lu passes the end of the stream\n", (unsigned long)c);
            return result | BQ_INVALID;
        }
        memcpy(before, state, state_words * e);
        k->run(word(k->in, pos, e), dst + (size_t)pos * e, n);

        /* The call may have written its n outputs and the state words, nothing else. */
        memcpy((unsigned char *)shadow + (size_t)(GUARD + pos) * e, dst + (size_t)pos * e, n * e);
        if ((result & BQ_GUARD) == 0U
            && (memcmp(k->out, shadow, OUT_WORDS * e) != 0 || !all_canary(k->state, 0U, GUARD, e)
                || !all_canary(k->state, GUARD + state_words, STATE_WORDS - state_words + GUARD, e))) {
            fail(k, t, "guard");
            printf("call %lu (blockSize %lu at sample %lu) wrote outside its outputs or its state\n",
                   (unsigned long)c, (unsigned long)n, (unsigned long)pos);
            result |= BQ_GUARD;
        }

        if (n == 0U) {
            for (uint32_t i = 0; i < state_words; i++) {
                expect(&m, "word after a zero-length call", i / 4U, word_bits(state, i, e), word_bits(before, i, e));
            }
        } else {
            expect(&m, "x[n-1]", 0U, word_bits(state, 0U, e), word_bits(k->in, pos + n - 1U, e));
            expect(&m, "x[n-2]", 0U, word_bits(state, 1U, e),
                   n >= 2U ? word_bits(k->in, pos + n - 2U, e) : word_bits(before, 0U, e));
            for (uint32_t s = 0; s < stages; s++) {
                if (n == 1U) {
                    expect(&m, "x[n-2]", s, word_bits(state, 4U * s + 1U, e), word_bits(before, 4U * s, e));
                    expect(&m, "y[n-2]", s, word_bits(state, 4U * s + 3U, e), word_bits(before, 4U * s + 2U, e));
                }
                if (s > 0U) {
                    expect(&m, "x[n-1]", s, word_bits(state, 4U * s, e), word_bits(state, 4U * s - 2U, e));
                    expect(&m, "x[n-2]", s, word_bits(state, 4U * s + 1U, e), word_bits(state, 4U * s - 1U, e));
                }
            }
            expect(&m, "y[n-1]", stages - 1U, word_bits(state, last + 2U, e), word_bits(dst, pos + n - 1U, e));
            expect(&m, "y[n-2]", stages - 1U, word_bits(state, last + 3U, e),
                   n >= 2U ? word_bits(dst, pos + n - 2U, e) : word_bits(before, last + 2U, e));
        }
        if (m.what != NULL && (result & BQ_STATE) == 0U) {
            fail(k, t, "state");
            printf("call %lu (blockSize %lu at sample %lu) stage %lu %s is 0x%0*lX, expected 0x%0*lX\n",
                   (unsigned long)c, (unsigned long)n, (unsigned long)pos, (unsigned long)m.stage, m.what,
                   (int)(2U * e), (unsigned long)m.got, (int)(2U * e), (unsigned long)m.want);
            result |= BQ_STATE;
        }
        pos += n;
    }
    if (pos != BQ_N) {
        fail(k, t, "invalid");
        printf("the split covers %lu of %lu samples\n", (unsigned long)pos, (unsigned long)BQ_N);
        return result | BQ_INVALID;
    }

    if (stream_differs(k, t, dst, &BQ_REF[t->ref], "the reference", 1)) {
        result |= BQ_STREAM;
    }
    if (split->count == 1U) {
        for (uint32_t i = 0; i < BQ_N; i++) {
            whole[i] = k->value(word(dst, i, e));
        }
        whole_type = t->type;
        whole_set = t->set;
        whole_stages = t->stages;
    } else if (whole_type != t->type || whole_set != t->set || whole_stages != t->stages) {
        fail(k, t, "invalid");
        printf("no one-block output to compare with\n");
        result |= BQ_INVALID;
    } else if ((result & BQ_STREAM) == 0U && stream_differs(k, t, dst, whole, "the one-block call", 0)) {
        result |= BQ_STREAM;
    }
    return result;
}

int main(void)
{
    unsigned passed = 0, failed[2] = {0}, total[2] = {0}, unknown = 0;
    regression_console_init();
    for (unsigned i = 0; i < COUNT(BQ_CASES); i++) {
        const bq_case_t *t = &BQ_CASES[i];
        if (t->type >= COUNT(KERNELS)) {
            printf("FAIL: case %u names no kernel\n", i);
            unknown++;
            continue;
        }
        total[t->type]++;
        if (run_case(&KERNELS[t->type], t) == 0U) {
            passed++;
        } else {
            failed[t->type]++;
        }
    }
    for (unsigned k = 0; k < COUNT(KERNELS); k++) {
        if (lowest_snr[k] < 1.0e300) {
            printf("INFO: %s streams within the bounds: largest error %.3g of its bound, lowest SNR %.1f dB\n",
                   KERNELS[k].name, worst_error[k], 10.0 * log10(lowest_snr[k]));
        }
        if (failed[k] != 0U) {
            printf("FAIL: %s %u of %u cases\n", KERNELS[k].name, failed[k], total[k]);
        }
    }
    if (failed[0] != 0U || failed[1] != 0U || unknown != 0U || passed != COUNT(BQ_CASES)) {
        return 1;
    }
    printf("PASS: %u biquad DF1 float state cases (%s)\n", passed, BQ_IMAGE);
    return 0;
}
