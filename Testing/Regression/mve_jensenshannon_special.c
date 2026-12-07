/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression for arm_jensenshannon_distance_f16 and
 * arm_jensenshannon_distance_f32 at the inputs their Helium loops cannot
 * compute: subnormals, zeros, a mean t from 2^126 (2^14) up, quotients
 * outside the normals, negatives, infinities and NaN. Built for Helium and
 * for the plain C paths; both images must pass.
 *
 * Each image also holds the plain C path of each kernel, built from the
 * same source with ARM_MATH_AUTOVECTORIZE under another name: the
 * reference. A call with a special pair of run_mve_jensenshannon_special.py
 * marked exact must return the reference's bits. A call with an ordinary
 * pair, or none, takes the Helium loop: a float32 result must be within
 * the bound of the runner of the reference, a float16 one finite (the
 * float16 loop's own precision is not checked here). The image prints a
 * hash of the reference bits of the exact calls, which the runner compares
 * across the two images.
 *
 * float16 values are handled as bits: Arm GNU 14.3.1 cannot run scalar
 * float16 code built for +nomve. The calls of the float16 functions are in
 * a second object built from this file with the float16 kernel's flags.
 */
#include "ARMCM55.h"
#include "dsp/distance_functions.h"
#include "dsp/distance_functions_f16.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float32_t jss_reference_f32(const float32_t *pA, const float32_t *pB, uint32_t blockSize);
uint16_t jss_kernel_f16(const uint16_t *pA, const uint16_t *pB, uint32_t blockSize);
uint16_t jss_reference_f16(const uint16_t *pA, const uint16_t *pB, uint32_t blockSize);

#if defined(JSS_F16_CALLER)
float16_t jss_reference_f16_raw(const float16_t *pA, const float16_t *pB, uint32_t blockSize);

uint16_t jss_kernel_f16(const uint16_t *pA, const uint16_t *pB, uint32_t blockSize)
{
    float16_t result = arm_jensenshannon_distance_f16((const float16_t *)(const void *)pA,
                                                      (const float16_t *)(const void *)pB, blockSize);
    uint16_t bits;
    memcpy(&bits, &result, sizeof(bits));
    return bits;
}

uint16_t jss_reference_f16(const uint16_t *pA, const uint16_t *pB, uint32_t blockSize)
{
    float16_t result = jss_reference_f16_raw((const float16_t *)(const void *)pA,
                                             (const float16_t *)(const void *)pB, blockSize);
    uint16_t bits;
    memcpy(&bits, &result, sizeof(bits));
    return bits;
}
#else

#include "regression_checks.h"
#include "jensenshannon_cases.h"

#define REPORT_LIMIT 12U
/* NaN guard elements after each input, which no path may read. */
#define GUARD 8U
#define GUARD16 0x7E00U
#define GUARD32 0x7FC00000U

enum { F16, F32, TYPE_COUNT };

#if defined(ARM_MATH_MVEF)
#define IMAGE "helium"
#else
#define IMAGE "scalar"
#endif

extern void regression_console_init(void);

static const char *const fn_name[TYPE_COUNT] = {"arm_jensenshannon_distance_f16", "arm_jensenshannon_distance_f32"};
static uint16_t a16[JSS_MAX_N + GUARD], b16[JSS_MAX_N + GUARD];
static uint32_t a32[JSS_MAX_N + GUARD], b32[JSS_MAX_N + GUARD];
static unsigned reported[TYPE_COUNT];

static void fault_report(const char *name)
{
    printf("FAIL: %s (" IMAGE ")\n", name);
    exit(1);
}
void HardFault_Handler(void) { fault_report("HardFault"); }
void MemManage_Handler(void) { fault_report("MemManage"); }
void BusFault_Handler(void) { fault_report("BusFault"); }
void UsageFault_Handler(void) { fault_report("UsageFault"); }

static float32_t f32_of(uint32_t b)
{
    float32_t v;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static uint32_t bits_of(float32_t v)
{
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static void fill(int type, uint32_t base, uint32_t n)
{
    for (uint32_t i = 0; i < n + GUARD; i++) {
        if (type == F16) {
            a16[i] = i < n ? JSS_F16_BASE_A[base][i] : GUARD16;
            b16[i] = i < n ? JSS_F16_BASE_B[base][i] : GUARD16;
        } else {
            a32[i] = i < n ? JSS_F32_BASE_A[base][i] : GUARD32;
            b32[i] = i < n ? JSS_F32_BASE_B[base][i] : GUARD32;
        }
    }
}

static void place(int type, uint32_t i, uint32_t pair)
{
    if (type == F16) {
        a16[i] = JSS_F16_PAIRS[pair][0];
        b16[i] = JSS_F16_PAIRS[pair][1];
    } else {
        a32[i] = JSS_F32_PAIRS[pair][0];
        b32[i] = JSS_F32_PAIRS[pair][1];
    }
}

/* FNV-1a over the reference bits of the exact calls. */
static uint32_t hash_step(uint32_t h, uint32_t bits)
{
    for (unsigned k = 0; k < 4U; k++) {
        h = (h ^ ((bits >> (8U * k)) & 0xFFU)) * 16777619U;
    }
    return h;
}

typedef struct {
    unsigned exact, exact_failed, ordinary, ordinary_failed, zero;
    uint32_t hash;
} tally_t;

static void check(int type, uint32_t n, uint32_t pair, uint32_t position, uint32_t base, tally_t *t)
{
    uint32_t got, ref;
    int exact = pair != JSS_NONE && (type == F16 ? JSS_F16_EXACT[pair] : JSS_F32_EXACT[pair]);
    int ok;
    fill(type, base, n);
    if (pair != JSS_NONE) {
        place(type, position, pair);
    }
    if (type == F16) {
        got = jss_kernel_f16(a16, b16, n);
        ref = jss_reference_f16(a16, b16, n);
    } else {
        got = bits_of(arm_jensenshannon_distance_f32((const float32_t *)(const void *)a32,
                                                     (const float32_t *)(const void *)b32, n));
        ref = bits_of(jss_reference_f32((const float32_t *)(const void *)a32, (const float32_t *)(const void *)b32,
                                        n));
    }
    if (exact) {
        t->exact++;
        t->hash = hash_step(t->hash, ref);
        ok = got == ref;
        t->exact_failed += !ok;
        t->zero += !ok && got == 0U;
    } else {
        t->ordinary++;
        if (type == F16) {
            ok = !regression_nonfinite_f16(&got) && !regression_nonfinite_f16(&ref);
        } else {
            double g = (double)f32_of(got), r = (double)f32_of(ref);
            ok = !regression_nonfinite_f32(&got) && !regression_nonfinite_f32(&ref)
                 && fabs(g - r) <= JSS_F32_BOUND_ABS + JSS_F32_BOUND_REL * fabs(r);
        }
        t->ordinary_failed += !ok;
    }
    if (!ok && reported[type]++ < REPORT_LIMIT) {
        printf("  %s n %u, pair %d at %u, base %u: reference 0x%08X, got 0x%08X\n", fn_name[type], (unsigned)n,
               pair == JSS_NONE ? -1 : (int)pair, (unsigned)position, (unsigned)base, (unsigned)ref,
               (unsigned)got);
    }
}

int main(void)
{
    unsigned failed = 0, total = 0;
    regression_console_init();
    for (int type = 0; type < TYPE_COUNT; type++) {
        uint32_t pairs = type == F16 ? JSS_F16_PAIR_COUNT : JSS_F32_PAIR_COUNT, calls = 0;
        tally_t t = {0, 0, 0, 0, 0, 2166136261U};
        for (uint32_t s = 0; s < sizeof(JSS_PLAIN_SIZES) / sizeof(JSS_PLAIN_SIZES[0]); s++) {
            check(type, JSS_PLAIN_SIZES[s], JSS_NONE, 0, calls++ % JSS_BASE_ROWS, &t);
        }
        for (uint32_t pair = 0; pair < pairs; pair++) {
            for (uint32_t s = 0; s < sizeof(JSS_SIZES) / sizeof(JSS_SIZES[0]); s++) {
                uint32_t n = JSS_SIZES[s];
                for (uint32_t k = 0; k < (n <= JSS_ALL_POSITIONS ? n : JSS_LONG_POSITION_COUNT); k++) {
                    check(type, n, pair, n <= JSS_ALL_POSITIONS ? k : JSS_LONG_POSITIONS[k],
                          calls++ % JSS_BASE_ROWS, &t);
                }
            }
        }
        printf("INFO: %s exact reference hash 0x%08X\n", fn_name[type], (unsigned)t.hash);
        if (t.exact_failed + t.ordinary_failed != 0U) {
            printf("FAIL: %s %u of %u exact calls (%u returned 0), %u of %u ordinary calls\n", fn_name[type],
                   t.exact_failed, t.exact, t.zero, t.ordinary_failed, t.ordinary);
        }
        failed += t.exact_failed + t.ordinary_failed;
        total += t.exact + t.ordinary;
    }
    if (failed == 0U) {
        printf("PASS: %u Jensen-Shannon calls (" IMAGE ")\n", total);
    }
    return 0;
}
#endif
