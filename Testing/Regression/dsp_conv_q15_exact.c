/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dsp/filtering_functions.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "conv_q15_cases.h"

#define CQ_OUT (2U * CQ_POOL - 1U)
#define CQ_DST (CQ_OUT + 4U)
#define CQ_SENTINEL ((q15_t)0x5A5A)

extern void regression_console_init(void);

static const char *current_kernel = "startup";

static void fault_report(const char *name)
{
    printf("FAIL: %s in %s (%s)\n", name, current_kernel, CQ_IMAGE);
    exit(1);
}
void HardFault_Handler(void) { fault_report("HardFault"); }
void MemManage_Handler(void) { fault_report("MemManage"); }
void BusFault_Handler(void) { fault_report("BusFault"); }
void UsageFault_Handler(void) { fault_report("UsageFault"); }

static q15_t narrow(int64_t s)
{
    s >>= 15;
    return (q15_t)(s < -32768 ? -32768 : (s > 32767 ? 32767 : s));
}

/* conv: sum of A[j] * B[i - j]; correlate (N = max(a, b)): sum of A[n] * B[n + N - 1 - k]. */
static q15_t conv_ref(const q15_t *a, uint32_t al, const q15_t *b, uint32_t bl, uint32_t i)
{
    int64_t s = 0;
    for (uint32_t j = 0; j < al; j++)
        if (j <= i && i - j < bl) s += (int32_t)a[j] * b[i - j];
    return narrow(s);
}

static q15_t corr_ref(const q15_t *a, uint32_t al, const q15_t *b, uint32_t bl, uint32_t k)
{
    const int32_t shift = (int32_t)(al > bl ? al : bl) - 1 - (int32_t)k;
    int64_t s = 0;
    for (int32_t n = 0; n < (int32_t)al; n++)
        if (n + shift >= 0 && n + shift < (int32_t)bl) s += (int32_t)a[n] * b[n + shift];
    return narrow(s);
}

static q15_t dst[CQ_DST], want[CQ_DST];
static unsigned total_calls, failed_kernels, failed[3][CQ_POOLS], calls[3][CQ_POOLS];
static const char *const KERNEL_NAMES[3] = {"conv", "correlate", "conv_partial"};

static void report(unsigned kernel, unsigned pool, uint32_t a, uint32_t b, uint32_t first, uint32_t n, int ok)
{
    ++total_calls;
    ++calls[kernel][pool];
    if (ok) return;
    if (failed[kernel][pool] < 3) {
        uint32_t at = 0;
        while (at < CQ_DST && dst[at] == want[at]) at++;
        printf("MISMATCH: arm_%s_q15 pool=%s srcALen=%lu srcBLen=%lu firstIndex=%lu numPoints=%lu pDst[%lu] "
               "got=%d expected=%d\n", KERNEL_NAMES[kernel], CQ_POOL_NAMES[pool], (unsigned long)a,
               (unsigned long)b, (unsigned long)first, (unsigned long)n, (unsigned long)at,
               at < CQ_DST ? dst[at] : 0, at < CQ_DST ? want[at] : 0);
    }
    ++failed[kernel][pool];
}

static void fill(q15_t *p, uint32_t from, uint32_t to, q15_t v)
{
    for (uint32_t i = from; i < to; i++) p[i] = v;
}

static void run_pair(unsigned pool, uint32_t a, uint32_t b)
{
    const q15_t *pa = CQ_A[pool], *pb = CQ_B[pool];
    const uint32_t full = a + b - 1U, corr = 2U * (a > b ? a : b) - 1U;

    current_kernel = "arm_conv_q15";
    fill(dst, 0, CQ_DST, CQ_SENTINEL);
    fill(want, 0, CQ_DST, CQ_SENTINEL);
    for (uint32_t i = 0; i < full; i++) want[i] = conv_ref(pa, a, pb, b, i);
    arm_conv_q15(pa, a, pb, b, dst);
    report(0, pool, a, b, 0, full, !memcmp(dst, want, sizeof(dst)));

    current_kernel = "arm_correlate_q15";
    fill(dst, 0, corr, 0);
    fill(dst, corr, CQ_DST, CQ_SENTINEL);
    fill(want, corr, CQ_DST, CQ_SENTINEL);
    for (uint32_t k = 0; k < corr; k++) want[k] = corr_ref(pa, a, pb, b, k);
    arm_correlate_q15(pa, a, pb, b, dst);
    report(1, pool, a, b, 0, corr, !memcmp(dst, want, sizeof(dst)));

    current_kernel = "arm_conv_partial_q15";
    for (uint32_t first = 0; first < full; first++) {
        const uint32_t rest = full - first;
        uint32_t points[sizeof(CQ_POINTS) / sizeof(CQ_POINTS[0]) + 1U], count = 0;
        int rest_listed = 0;
        for (unsigned p = 0; p < sizeof(CQ_POINTS) / sizeof(CQ_POINTS[0]); p++) {
            if (CQ_POINTS[p] > rest) continue;
            rest_listed |= CQ_POINTS[p] == rest;
            points[count++] = CQ_POINTS[p];
        }
        if (!rest_listed) points[count++] = rest;
        for (uint32_t p = 0; p < count; p++) {
            const uint32_t n = points[p];
            fill(dst, 0, CQ_DST, CQ_SENTINEL);
            fill(want, 0, CQ_DST, CQ_SENTINEL);
            for (uint32_t i = first; i < first + n; i++) want[i] = conv_ref(pa, a, pb, b, i);
            arm_status status = arm_conv_partial_q15(pa, a, pb, b, dst, first, n);
            report(2, pool, a, b, first, n, status == ARM_MATH_SUCCESS && !memcmp(dst, want, sizeof(dst)));
        }
    }
}

int main(void)
{
    regression_console_init();
    for (unsigned pool = 0; pool < CQ_POOLS; pool++)
        for (unsigned x = 0; x < sizeof(CQ_LENGTHS) / sizeof(CQ_LENGTHS[0]); x++)
            for (unsigned y = 0; y < sizeof(CQ_LENGTHS) / sizeof(CQ_LENGTHS[0]); y++)
                run_pair(pool, CQ_LENGTHS[x], CQ_LENGTHS[y]);
    for (unsigned k = 0; k < 3; k++) {
        int kernel_failed = 0;
        for (unsigned pool = 0; pool < CQ_POOLS; pool++) {
            if (calls[k][pool] != CQ_CALLS[k]) {
                printf("FAIL: case plan of arm_%s_q15 %s has %u calls, expected %lu\n", KERNEL_NAMES[k],
                       CQ_POOL_NAMES[pool], calls[k][pool], (unsigned long)CQ_CALLS[k]);
                kernel_failed = 1;
            } else if (failed[k][pool]) {
                printf("FAIL: arm_%s_q15 %s %u of %u calls\n", KERNEL_NAMES[k], CQ_POOL_NAMES[pool],
                       failed[k][pool], calls[k][pool]);
                kernel_failed = 1;
            }
        }
        failed_kernels += (unsigned)kernel_failed;
    }
    if (failed_kernels == 0)
        printf("PASS: %u Q15 convolution and correlation calls (%s)\n", total_calls, CQ_IMAGE);
    return 0;
}
