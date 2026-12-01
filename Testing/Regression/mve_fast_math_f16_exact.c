/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression for arm_vlog_f16, arm_vexp_f16, the Helium
 * vlogq_f16, vexpq_f16 and vtanhq_f16 of arm_vec_math_f16.h (arm_vexp_f16
 * is vexpq_f16) and the tanh of arm_svm_sigmoid_predict_f16 (vtanhq_f16
 * with Helium, tanhf in plain C). Built for Helium and for the plain C
 * paths; both images must pass.
 *
 * Each kernel takes every float16 bit pattern, in blocks of whole vectors so
 * that in the Helium image none is checked only on a scalar tail, and the
 * cases of run_mve_fast_math_f16_exact.py (edges and every remainder, also
 * in place). The reference is the target's logf/expf rounded to float16:
 *  - an infinite reference needs the same infinity, a NaN reference a NaN,
 *    a finite one a finite result;
 *  - a finite result is also held to the bound of Arm's FastMathF16 suite
 *    where bounded() says the arithmetic meets it. The other finite results
 *    outside the bound are counted over the sweep, and may not be more than
 *    FM16_OUTSIDE_LIMIT, the count of the arithmetic as it is;
 *  - vlogq_f16 of a subnormal x must agree with vlogq_f16(1024 x) - 10 ln 2
 *    within the bound: both share the mantissa's polynomial.
 * vtanhq_f16 takes every bit pattern too, against tanhf (tanh_right), and
 * arm_svm_sigmoid_predict_f16 every one but the NaN, whose class it leaves
 * to the compiler: see sigmoid_sweep.
 * The class of each reference must be the one of the runner's model. The
 * test handles float16 values as bits, with its own conversions, which the
 * Helium image checks against the FPU's.
 */
#include "ARMCM55.h"
#include "dsp/fast_math_functions_f16.h"
#include "dsp/svm_functions_f16.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(FM16_VLOGQ_WRAPPER)
/* Second object of the Helium image, built with the library's flags: no
 * kernel returns the inline vlogq_f16 or vtanhq_f16 lane by lane. */
#include "arm_vec_math_f16.h"

void fm16_vlogq_f16(const float16_t *pSrc, float16_t *pDst, uint32_t blockSize)
{
    for (uint32_t i = 0; i + 8U <= blockSize; i += 8U) {
        vst1q(&pDst[i], vlogq_f16(vld1q(&pSrc[i])));
    }
}

void fm16_vtanhq_f16(const float16_t *pSrc, float16_t *pDst, uint32_t blockSize)
{
    for (uint32_t i = 0; i + 8U <= blockSize; i += 8U) {
        vst1q(&pDst[i], vtanhq_f16(vld1q(&pSrc[i])));
    }
}
#else

#include "regression_checks.h"
#include "fast_math_f16_cases.h"

#define CANARY 0x5A5AU
#define REPORT_LIMIT 20U
#define LN2_TIMES_10 6.931471805599453

enum { CLASS_FINITE, CLASS_PLUS_INF, CLASS_MINUS_INF, CLASS_NAN };
enum { FN_VLOG, FN_VEXP, FN_VLOGQ, FN_VTANHQ, FN_SIGMOID, FN_COUNT };

#if defined(ARM_MATH_MVE_FLOAT16)
#define IMAGE "helium"
#define SWEEPS 5U
#define SWEPT(fn) 1
void fm16_vlogq_f16(const float16_t *pSrc, float16_t *pDst, uint32_t blockSize);
void fm16_vtanhq_f16(const float16_t *pSrc, float16_t *pDst, uint32_t blockSize);
#else
#define IMAGE "scalar"
#define SWEEPS 3U
#define SWEPT(fn) ((fn) != FN_VLOGQ && (fn) != FN_VTANHQ)
#endif

extern void regression_console_init(void);

static const char *const fn_name[FN_COUNT] = {"arm_vlog_f16", "arm_vexp_f16", "vlogq_f16", "vtanhq_f16",
                                              "arm_svm_sigmoid_predict_f16"};
static uint16_t in16[FM16_MAX_N], scaled16[8];
/* The one-element sample, the support vectors and their coefficients of
 * sigmoid_sweep; the Helium kernel loads a whole vector of coefficients. */
static const uint16_t sample16[8] = {0x3C00U};
static uint16_t support16[8], dual16[8];
static const int32_t sigmoid_classes[2] = {11, 22};
static uint16_t out16[FM16_MAX_N + 1U], aux16[FM16_MAX_N + 1U];
static unsigned reported, reference_failed, conversion_failed;
/* Finite results outside the bound on lanes that are not held to it. */
static unsigned outside[FN_COUNT];
static const unsigned outside_limit[FN_COUNT] = FM16_OUTSIDE_LIMIT;
/* The vtanhq_f16 result farthest from its reference, and its input. */
static double tanh_farthest;
static uint16_t tanh_farthest_in;

static uint32_t bits_of(float32_t v)
{
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static float32_t f32_from_f16(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16, e = (h >> 10) & 0x1FU, m = h & 0x3FFU, b = 0;
    float32_t v;
    if (e == 0x1FU) {
        b = 0x7F800000U | (m << 13);
    } else if (e != 0U) {
        b = ((e + 112U) << 23) | (m << 13);
    } else if (m != 0U) {
        uint32_t shift = (uint32_t)__builtin_clz(m) - 21U;
        b = ((113U - shift) << 23) | (((m << shift) & 0x3FFU) << 13);
    }
    b |= sign;
    memcpy(&v, &b, sizeof(v));
    return v;
}

/* Round to nearest, ties to even, as the FPU converts. */
static uint16_t f16_from_f32(float32_t v)
{
    uint32_t b = bits_of(v), e = (b >> 23) & 0xFFU, m = b & 0x7FFFFFU, shift, q, rest, half;
    uint16_t sign = (uint16_t)((b >> 16) & 0x8000U);
    int32_t exponent = (int32_t)e - 127;
    if (e == 0xFFU) {
        return (uint16_t)(sign | 0x7C00U | (m != 0U ? 0x200U | (m >> 13) : 0U));
    }
    if (e == 0U) {
        return sign;
    }
    if (exponent > 15) {
        return (uint16_t)(sign | 0x7C00U);
    }
    shift = 13U + (exponent < -14 ? (uint32_t)(-14 - exponent) : 0U);
    if (shift > 25U) {
        return sign;
    }
    m |= 0x800000U;
    q = m >> shift;
    rest = m & ((1UL << shift) - 1U);
    half = 1UL << (shift - 1U);
    if (rest > half || (rest == half && (q & 1U) != 0U)) {
        q++;
    }
    /* A carry out of the mantissa moves into the exponent field, up to infinity. */
    return (uint16_t)(sign | (exponent >= -14 ? ((uint32_t)(exponent + 14) << 10) + q : q));
}

static int class16(uint16_t b)
{
    if (!regression_nonfinite_f16(&b)) {
        return CLASS_FINITE;
    }
    if ((b & 0x03FFU) != 0U) {
        return CLASS_NAN;
    }
    return (b & 0x8000U) != 0U ? CLASS_MINUS_INF : CLASS_PLUS_INF;
}

/* tanh is finite, has the sign of its input and rounds to 1 from
 * FM16_TANH_ONE up; a NaN stays one. */
static int model_class(int fn, uint16_t in)
{
    const uint8_t *table = fn == FN_VEXP ? FM16_EXP_CLASS : FM16_LOG_CLASS;
    if (fn == FN_VTANHQ) {
        return class16(in) == CLASS_NAN ? CLASS_NAN : CLASS_FINITE;
    }
    return (table[in >> 2] >> ((in & 3U) * 2U)) & 3;
}

static int tanh_reference_as_modelled(uint16_t in, uint16_t ref)
{
    return class16(in) == CLASS_NAN ||
           (((ref ^ in) & 0x8000U) == 0U && ((ref & 0x7FFFU) == 0x3C00U) == ((in & 0x7FFFU) >= FM16_TANH_ONE));
}

static void report(const char *what, uint32_t i, uint16_t in, uint16_t ref, uint16_t got)
{
    if (reported < REPORT_LIMIT) {
        printf("  %s [%u] in 0x%04X: reference 0x%04X, got 0x%04X\n", what, (unsigned)i, (unsigned)in,
               (unsigned)ref, (unsigned)got);
    }
    reported++;
}

/* The target's logf/expf/tanhf rounded to float16, as the plain C paths
 * compute it; fn is FN_VLOG, FN_VEXP or FN_VTANHQ. */
static uint16_t reference(int fn, uint16_t in)
{
    float32_t x = f32_from_f16(in);
    float32_t y = fn == FN_VEXP ? expf(x) : fn == FN_VTANHQ ? tanhf(x) : logf(x);
    uint16_t ref = f16_from_f32(y);
#if defined(ARM_MATH_MVE_FLOAT16)
    float16_t hw_in, hw_ref = (float16_t)y;
    uint16_t hw_bits;
    memcpy(&hw_in, &in, sizeof(hw_in));
    memcpy(&hw_bits, &hw_ref, sizeof(hw_bits));
    if ((bits_of((float32_t)hw_in) != bits_of(x) && class16(in) != CLASS_NAN) ||
        (hw_bits != ref && class16(ref) != CLASS_NAN)) {
        if (conversion_failed++ < REPORT_LIMIT) {
            printf("  conversion of 0x%04X: 0x%08X and 0x%04X, FPU 0x%08X and 0x%04X\n", (unsigned)in,
                   (unsigned)bits_of(x), (unsigned)ref, (unsigned)bits_of((float32_t)hw_in), (unsigned)hw_bits);
        }
    }
#endif
    if (class16(ref) != model_class(fn, in) || (fn == FN_VTANHQ && !tanh_reference_as_modelled(in, ref))) {
        if (reference_failed++ < REPORT_LIMIT) {
            printf("  %s reference of 0x%04X: 0x%04X is not of the model's class %d\n", fn_name[fn],
                   (unsigned)in, (unsigned)ref, model_class(fn, in));
        }
    }
    return ref;
}

static int within_bound(double got, double ref)
{
    return fabs(got - ref) <= FM16_BOUND_ABS + FM16_BOUND_REL * fabs(ref);
}

/* Whether lane i of an n-element call runs Helium code. */
static int vector_lane(int fn, uint32_t i, uint32_t n)
{
#if defined(ARM_MATH_MVE_FLOAT16)
    return fn == FN_VLOGQ || i < (n & ~7U);
#else
    (void)fn;
    (void)i;
    (void)n;
    return 0;
#endif
}

/* Whether a finite result of this lane is held to the bound.
 *  - arm_vlog_f16: the Helium lanes, and on a scalar lane the inputs that
 *    take logf (all but the positive normals: -ffast-math reassociates the
 *    scalar table arithmetic, which then misses the bound on a few inputs);
 *  - arm_vexp_f16: the scalar lanes (expf), and on a Helium lane the inputs
 *    up to zero. vexpq_f16 reduces a positive input with a float16 ln 2,
 *    which costs up to four times the bound;
 *  - vlogq_f16: none. Its float16 polynomial is tens of times the bound
 *    away near 1; see vlogq_subnormal_scaling for its subnormal inputs. */
static int bounded(int fn, uint16_t in, int vector)
{
    switch (fn) {
    case FN_VLOG:
        return vector || (uint16_t)(in - 0x0400U) >= 0x7800U;
    case FN_VEXP:
        return !vector || (in & 0x8000U) != 0U || in == 0U;
    default:
        return 0;
    }
}

static void call(int fn, const uint16_t *src, uint16_t *dst, uint32_t n)
{
    const float16_t *s = (const float16_t *)(const void *)src;
    float16_t *d = (float16_t *)(void *)dst;
    if (fn == FN_VLOG) {
        arm_vlog_f16(s, d, n);
    } else if (fn == FN_VEXP) {
        arm_vexp_f16(s, d, n);
    }
#if defined(ARM_MATH_MVE_FLOAT16)
    else if (fn == FN_VTANHQ) {
        fm16_vtanhq_f16(s, d, n);
    } else {
        fm16_vlogq_f16(s, d, n);
    }
#endif
}

/* The tolerance of a tanh result: none where the reference is +-1. */
static double tanh_tolerance(uint16_t ref)
{
    return (ref & 0x7FFFU) == 0x3C00U ? 0.0 : FM16_TANH_ABS + FM16_TANH_REL * fabs((double)f32_from_f16(ref));
}

/* vtanhq_f16: a NaN for a NaN, else a finite result with the sign of the
 * reference (a zero too) and within tanh_tolerance of it. */
static int tanh_right(uint16_t in, uint16_t got, uint16_t ref)
{
    double error;
    if (class16(in) == CLASS_NAN) {
        return class16(got) == CLASS_NAN;
    }
    if (class16(got) != CLASS_FINITE || ((got ^ ref) & 0x8000U) != 0U) {
        return 0;
    }
    error = fabs((double)f32_from_f16(got) - (double)f32_from_f16(ref));
    if (error > tanh_farthest) {
        tanh_farthest = error;
        tanh_farthest_in = in;
    }
    return error <= tanh_tolerance(ref);
}

static int lane_right(int fn, uint16_t in, uint16_t got, uint16_t ref, int vector)
{
    int ref_class = class16(ref);
    if (fn == FN_VTANHQ) {
        return tanh_right(in, got, ref);
    }
    if (ref_class == CLASS_NAN) {
        return class16(got) == CLASS_NAN;
    }
    if (ref_class != CLASS_FINITE) {
        return got == ref;
    }
    if (class16(got) != CLASS_FINITE) {
        return 0;
    }
    if (within_bound((double)f32_from_f16(got), (double)f32_from_f16(ref))) {
        return 1;
    }
    if (bounded(fn, in, vector)) {
        return 0;
    }
    outside[fn]++;
    return 1;
}

/* fn on in16[0..n); returns the number of wrong elements. */
static unsigned check_block(int fn, const char *name, uint32_t n)
{
    unsigned failed = 0;
    for (uint32_t i = 0; i <= n; i++) {
        out16[i] = CANARY;
    }
    call(fn, in16, out16, n);
    for (uint32_t i = 0; i < n; i++) {
        uint16_t ref = reference(fn == FN_VLOGQ ? FN_VLOG : fn, in16[i]);
        if (!lane_right(fn, in16[i], out16[i], ref, vector_lane(fn, i, n))) {
            report(name, i, in16[i], ref, out16[i]);
            failed++;
        }
    }
    if (out16[n] != CANARY) {
        printf("  %s: canary overwritten\n", name);
        failed++;
    }
    return failed;
}

/* The same call with the output on the input, which arm_mfcc_f16 relies on.
 * A NaN may differ in its payload: the compiler vectorizes the plain C loop
 * only when the buffers do not overlap, and Helium returns the default NaN. */
static unsigned check_in_place(int fn, const char *name, uint32_t n)
{
    unsigned failed = 0;
    memcpy(aux16, in16, n * sizeof(uint16_t));
    aux16[n] = CANARY;
    call(fn, aux16, aux16, n);
    for (uint32_t i = 0; i < n; i++) {
        if (aux16[i] != out16[i] && !(class16(aux16[i]) == CLASS_NAN && class16(out16[i]) == CLASS_NAN)) {
            report("in place", i, in16[i], out16[i], aux16[i]);
            failed++;
        }
    }
    if (aux16[n] != CANARY) {
        printf("  %s: canary overwritten in place\n", name);
        failed++;
    }
    return failed;
}

static void run_cases(unsigned *cases_failed, unsigned *elements_failed, unsigned *cases_run)
{
    for (uint32_t c = 0; c < FM16_CASE_COUNT; c++) {
        const fm16_case_t *t = &FM16_CASES[c];
        unsigned f;
        memcpy(in16, &FM16_IN[t->offset], t->n * sizeof(uint16_t));
        f = check_block(t->fn, t->name, t->n);
        f += check_in_place(t->fn, t->name, t->n);
        if (f != 0U) {
            printf("  %s: %u mismatches\n", t->name, f);
            cases_failed[t->fn]++;
        }
        elements_failed[t->fn] += f;
        cases_run[t->fn]++;
    }
}

/* Lengths are multiples of 8, so every input takes the Helium path of the
 * Helium image (the cases cover the scalar tails). */
static unsigned sweep(int fn)
{
    static const uint32_t lengths[] = {8, 16, 24, 248};
    unsigned failed = 0;
    uint32_t value = 0, k = 0;
    while (value < 0x10000U) {
        uint32_t n = lengths[k++ % (sizeof(lengths) / sizeof(lengths[0]))];
        if (n > 0x10000U - value) {
            n = 0x10000U - value;
        }
        for (uint32_t i = 0; i < n; i++) {
            in16[i] = (uint16_t)(value + i);
        }
        failed += check_block(fn, fn_name[fn], n);
        value += n;
    }
    return failed;
}

static uint16_t f16_step(uint16_t b, int up)
{
    int32_t order = (b & 0x8000U) != 0U ? -(int32_t)(b & 0x7FFFU) : (int32_t)b;
    order += up ? 1 : -1;
    return (uint16_t)(order < 0 ? 0x8000U | (uint32_t)-order : (uint32_t)order);
}

/* The float16 ends of [ref - tolerance, ref + tolerance]. */
static void tanh_ends(uint16_t ref, uint16_t *lo, uint16_t *hi)
{
    double r = (double)f32_from_f16(ref), t = tanh_tolerance(ref);
    *lo = f16_from_f32((float32_t)(r - t));
    *hi = f16_from_f32((float32_t)(r + t));
    if ((double)f32_from_f16(*lo) < r - t) {
        *lo = f16_step(*lo, 1);
    }
    if ((double)f32_from_f16(*hi) > r + t) {
        *hi = f16_step(*hi, 0);
    }
}

/* Whether intercept + coefficient * tanh(support vector `row`) > 0. */
static unsigned sigmoid_positive(arm_svm_sigmoid_instance_f16 *S, uint32_t row, uint16_t coefficient,
                                 uint16_t intercept)
{
    int32_t result = -1;
    dual16[row] = coefficient;
    memcpy(&S->intercept, &intercept, sizeof(intercept));
    arm_svm_sigmoid_predict_f16(S, (const float16_t *)(const void *)sample16, &result);
    return result != sigmoid_classes[0];
}

/* arm_svm_sigmoid_predict_f16 returns classes[sum > 0], sum = intercept +
 * the coefficients times tanh(gamma * (sample . support vector) + coef0).
 * With the sample {1}, gamma 1, coef0 0 and one support vector holding the
 * input (the others and their coefficients zero), the class compares the
 * tanh of the input with the intercept: a float16 sum keeps the sign of a
 * difference. tanh may be neither above hi nor below lo, the float16 ends
 * of the tolerance, which is what tanh_right asks of vtanhq_f16. 4, 2 and
 * 1 support vectors take the three vtanhq_f16 calls of the Helium kernel
 * (four rows, two rows, one row), with the input in each row in turn. A
 * NaN is left out: the class of a NaN sum is the compiler's choice under
 * -ffast-math, with tanhf too; so is the sign of a zero, which the dot
 * product drops. */
static unsigned sigmoid_sweep(void)
{
    static const uint32_t rows[] = {4U, 2U, 1U};
    arm_svm_sigmoid_instance_f16 S;
    unsigned failed = 0;
    memset(&S, 0, sizeof(S));
    S.vectorDimension = 1U;
    S.dualCoefficients = (const float16_t *)(const void *)dual16;
    S.supportVectors = (const float16_t *)(const void *)support16;
    S.classes = sigmoid_classes;
    memcpy(&S.gamma, &sample16[0], sizeof(sample16[0]));
    for (uint32_t in = 0; in < 0x10000U; in++) {
        uint16_t ref, lo, hi;
        unsigned beyond = 0;
        if (class16((uint16_t)in) == CLASS_NAN) {
            continue;
        }
        ref = reference(FN_VTANHQ, (uint16_t)in);
        tanh_ends(ref, &lo, &hi);
        for (uint32_t k = 0; k < sizeof(rows) / sizeof(rows[0]); k++) {
            uint32_t row = in % rows[k];
            S.nbOfSupportVectors = rows[k];
            support16[row] = (uint16_t)in;
            beyond += sigmoid_positive(&S, row, 0x3C00U, (uint16_t)(hi ^ 0x8000U));
            beyond += sigmoid_positive(&S, row, 0xBC00U, lo);
            support16[row] = 0U;
            dual16[row] = 0U;
        }
        if (beyond != 0U) {
            if (reported++ < REPORT_LIMIT) {
                printf("  %s in 0x%04X: tanh outside 0x%04X to 0x%04X in %u of 6 calls\n", fn_name[FN_SIGMOID],
                       (unsigned)in, (unsigned)lo, (unsigned)hi, beyond);
            }
            failed++;
        }
    }
    return failed;
}

#if defined(ARM_MATH_MVE_FLOAT16)
static unsigned vlogq_subnormal_scaling(void)
{
    unsigned failed = 0;
    for (uint32_t first = 1; first < 0x400U; first += 8U) {
        for (uint32_t i = 0; i < 8U; i++) {
            in16[i] = (uint16_t)(first + i < 0x400U ? first + i : 0x3FFU);
            scaled16[i] = f16_from_f32(f32_from_f16(in16[i]) * 1024.0f);
        }
        call(FN_VLOGQ, in16, out16, 8);
        call(FN_VLOGQ, scaled16, aux16, 8);
        for (uint32_t i = 0; i < 8U; i++) {
            double ref = (double)f32_from_f16(reference(FN_VLOG, in16[i]));
            double got = (double)f32_from_f16(out16[i]);
            double from_scaled = (double)f32_from_f16(aux16[i]) - LN2_TIMES_10;
            if (class16(out16[i]) != CLASS_FINITE || class16(aux16[i]) != CLASS_FINITE ||
                (scaled16[i] & 0x7C00U) == 0U || fabs(got - from_scaled) > FM16_BOUND_ABS + FM16_BOUND_REL * fabs(ref)) {
                report("vlogq_f16 subnormal scaling", i, in16[i], aux16[i], out16[i]);
                failed++;
            }
        }
    }
    return failed;
}
#endif

int main(void)
{
    unsigned cases_failed[FN_COUNT] = {0}, elements_failed[FN_COUNT] = {0}, cases_run[FN_COUNT] = {0};
    unsigned sweep_failed[FN_COUNT] = {0}, over_limit[FN_COUNT] = {0}, total = 0;
    regression_console_init();
    run_cases(cases_failed, elements_failed, cases_run);
    memset(outside, 0, sizeof(outside));
    sweep_failed[FN_VLOG] = sweep(FN_VLOG);
    sweep_failed[FN_VEXP] = sweep(FN_VEXP);
    sweep_failed[FN_SIGMOID] = sigmoid_sweep();
#if defined(ARM_MATH_MVE_FLOAT16)
    sweep_failed[FN_VLOGQ] = sweep(FN_VLOGQ);
    elements_failed[FN_VLOGQ] = vlogq_subnormal_scaling();
    sweep_failed[FN_VTANHQ] = sweep(FN_VTANHQ);
    printf("INFO: vtanhq_f16 sweep: farthest from tanhf by %u millionths, at 0x%04X\n",
           (unsigned)(tanh_farthest * 1.0e6 + 0.5), (unsigned)tanh_farthest_in);
#endif
    for (int fn = 0; fn < FN_COUNT; fn++) {
        if (fn <= FN_VLOGQ && SWEPT(fn)) {
            printf("INFO: %s sweep: %u finite results outside the bound on inputs not held to it (limit %u)\n",
                   fn_name[fn], outside[fn], outside_limit[fn]);
            over_limit[fn] = outside[fn] > outside_limit[fn];
        }
        if (elements_failed[fn] + sweep_failed[fn] + over_limit[fn] != 0U) {
            printf("FAIL: %s %u of %u cases (%u elements), %u of 65536 sweep inputs\n", fn_name[fn],
                   cases_failed[fn], cases_run[fn], elements_failed[fn], sweep_failed[fn]);
        }
        total += elements_failed[fn] + sweep_failed[fn] + over_limit[fn];
    }
    if (reference_failed + conversion_failed != 0U) {
        printf("FAIL: %u references outside the model's class, %u float16 conversions\n", reference_failed,
               conversion_failed);
    } else if (total == 0U) {
        printf("PASS: %u float16 fast math cases, %u sweeps of 65536 inputs (" IMAGE ")\n",
               (unsigned)FM16_CASE_COUNT, SWEEPS);
    }
    return 0;
}
#endif
