/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dsp/filtering_functions.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "conv_partial_cases.h"

#define CPL_FULL (2U * CPL_POOL - 1U)
#define CPL_DST (CPL_FULL + 2U)
#define CPL_SENTINEL 0xA5

extern void regression_console_init(void);

static const char *current_kernel = "startup";

static void fault_report(const char *name)
{
    printf("FAIL: %s in %s (%s)\n", name, current_kernel, CPL_IMAGE);
    exit(1);
}
void HardFault_Handler(void) { fault_report("HardFault"); }
void MemManage_Handler(void) { fault_report("MemManage"); }
void BusFault_Handler(void) { fault_report("BusFault"); }
void UsageFault_Handler(void) { fault_report("UsageFault"); }

static int64_t exact_sum(const int32_t *a, uint32_t al, const int32_t *b, uint32_t bl, uint32_t i)
{
    int64_t s = 0;
    for (uint32_t j = 0; j < al; j++)
        if (j <= i && i - j < bl) s += (int64_t)a[j] * b[i - j];
    return s;
}

static int64_t saturate(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* Output sample i from the convolution sum, as each kernel's arithmetic defines it. */
static void reference(const char *kind, const int32_t *a, uint32_t al, const int32_t *b, uint32_t bl, uint32_t i,
                      void *out)
{
    int64_t s = exact_sum(a, al, b, bl, i);
    if (!strcmp(kind, "f32")) {
        float32_t v = (float32_t)s;
        memcpy(out, &v, sizeof(v));
    } else if (!strcmp(kind, "q7")) {
        *(q7_t *)out = (q7_t)saturate(s >> 7, -128, 127);
    } else if (!strcmp(kind, "q15")) {
        *(q15_t *)out = (q15_t)saturate(s >> 15, -32768, 32767);
    } else if (!strcmp(kind, "q31")) {
        *(q31_t *)out = (q31_t)(s >> 31);
    } else if (!strcmp(kind, "fast_q15")) {
        *(q15_t *)out = (q15_t)((int32_t)(uint32_t)(uint64_t)s >> 15);
    } else {
        uint32_t f = 0;
        for (uint32_t j = 0; j < al; j++)
            if (j <= i && i - j < bl) f += (uint32_t)(int32_t)(((int64_t)a[j] * b[i - j]) >> 32);
        *(q31_t *)out = (q31_t)(f << 1);
    }
}

typedef arm_status (*partial_fn)(const void *, uint32_t, const void *, uint32_t, void *, uint32_t, uint32_t);

#define WRAP(K, T)                                                                                     \
    static arm_status call_##K(const void *a, uint32_t al, const void *b, uint32_t bl, void *d,        \
                               uint32_t first, uint32_t n)                                             \
    {                                                                                                  \
        return arm_conv_partial_##K((const T *)a, al, (const T *)b, bl, (T *)d, first, n);             \
    }
WRAP(f32, float32_t)
WRAP(q7, q7_t)
WRAP(q15, q15_t)
WRAP(q31, q31_t)
WRAP(fast_q15, q15_t)
WRAP(fast_q31, q31_t)

static unsigned total_calls, failed_kernels;

static int late(uint32_t a, uint32_t b, uint32_t first)
{
    return (a < b ? a : b) > 1U && first > (a > b ? a : b);
}

static void check_window(const char *kind, partial_fn fn, const void *pa, const void *pb, const int32_t *ia,
                         const int32_t *ib, size_t size, uint32_t a, uint32_t b, uint32_t first, uint32_t n,
                         unsigned *failed, unsigned *failed_late)
{
    static uint8_t dst[CPL_DST * sizeof(q31_t)], want[CPL_DST * sizeof(q31_t)];
    const uint32_t full = a + b - 1U;
    const int error = first + n > full;
    memset(dst, CPL_SENTINEL, sizeof(dst));
    memset(want, CPL_SENTINEL, sizeof(want));
    if (!error)
        for (uint32_t i = first; i < first + n; i++) reference(kind, ia, a, ib, b, i, want + i * size);
    arm_status status = fn(pa, a, pb, b, dst, first, n);
    ++total_calls;
    if (status == (error ? ARM_MATH_ARGUMENT_ERROR : ARM_MATH_SUCCESS) && !memcmp(dst, want, sizeof(dst)))
        return;
    if (*failed < 4) {
        uint32_t at = 0;
        while (at < CPL_DST && !memcmp(dst + at * size, want + at * size, size)) at++;
        printf("MISMATCH: arm_conv_partial_%s srcALen=%lu srcBLen=%lu firstIndex=%lu numPoints=%lu status=%d "
               "first difference at pDst[%lu]\n", kind, (unsigned long)a, (unsigned long)b,
               (unsigned long)first, (unsigned long)n, (int)status, (unsigned long)at);
    }
    ++*failed;
    *failed_late += !error && late(a, b, first);
}

static void run_kernel(const char *kind, partial_fn fn, const void *pa, const void *pb, const int32_t *ia,
                       const int32_t *ib, size_t size)
{
    unsigned failed = 0, failed_late = 0, windows = 0;
    current_kernel = kind;
    for (unsigned x = 0; x < sizeof(CPL_LENGTHS) / sizeof(CPL_LENGTHS[0]); x++) {
        for (unsigned y = 0; y < sizeof(CPL_LENGTHS) / sizeof(CPL_LENGTHS[0]); y++) {
            const uint32_t a = CPL_LENGTHS[x], b = CPL_LENGTHS[y], full = a + b - 1U;
            for (uint32_t first = 0; first < full; first++) {
                const uint32_t rest = full - first;
                int rest_listed = 0;
                for (unsigned p = 0; p < sizeof(CPL_POINTS) / sizeof(CPL_POINTS[0]); p++) {
                    if (CPL_POINTS[p] > rest) continue;
                    rest_listed |= CPL_POINTS[p] == rest;
                    check_window(kind, fn, pa, pb, ia, ib, size, a, b, first, CPL_POINTS[p], &failed,
                                 &failed_late);
                    windows++;
                }
                if (!rest_listed) {
                    check_window(kind, fn, pa, pb, ia, ib, size, a, b, first, rest, &failed, &failed_late);
                    windows++;
                }
            }
            check_window(kind, fn, pa, pb, ia, ib, size, a, b, 0, full + 1U, &failed, &failed_late);
        }
    }
    if (windows != CPL_WINDOWS) {
        printf("FAIL: case plan of arm_conv_partial_%s has %u windows, expected %u\n", kind, windows, CPL_WINDOWS);
        failed_kernels++;
    } else if (failed) {
        printf("FAIL: arm_conv_partial_%s %u of %u windows, %u late\n", kind, failed, windows, failed_late);
        failed_kernels++;
    }
}

static int32_t wide_a[CPL_POOL + CPL_PAD], wide_b[CPL_POOL + CPL_PAD];

#define RUN(K, KU)                                                                                     \
    do {                                                                                               \
        for (unsigned i = 0; i < CPL_POOL + CPL_PAD; i++) {                                            \
            wide_a[i] = (int32_t)CPL_##KU##_A[i];                                                      \
            wide_b[i] = (int32_t)CPL_##KU##_B[i];                                                      \
        }                                                                                              \
        run_kernel(#K, call_##K, CPL_##KU##_A, CPL_##KU##_B, wide_a, wide_b, sizeof(CPL_##KU##_A[0])); \
    } while (0)

int main(void)
{
    regression_console_init();
    RUN(f32, F32);
    RUN(q7, Q7);
    RUN(q15, Q15);
    RUN(q31, Q31);
    RUN(fast_q15, FAST_Q15);
    RUN(fast_q31, FAST_Q31);
    if (failed_kernels == 0)
        printf("PASS: %u partial convolution calls (%s)\n", total_calls, CPL_IMAGE);
    return 0;
}
