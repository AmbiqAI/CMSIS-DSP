/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the Helium arm_float_to_q7, arm_float_to_q15,
 * arm_float_to_q31 and arm_f16_to_q15 return the scalar paths' result bit for
 * bit, with and without ARM_MATH_ROUNDING. The scalar paths scale in float,
 * add +-0.5 in float when ARM_MATH_ROUNDING is defined, truncate toward zero
 * with a C cast and saturate. The Helium paths converted with VCVTA (to
 * nearest, ties away from zero) whatever the macro said, and only their
 * scalar tails followed it.
 *
 * run_mve_float_to_q_exact.py generates float_to_q_cases.h: the float32
 * inputs, the expected outputs of each kernel for this build (the scalar
 * arithmetic, in Python), a flag per input and kernel where the scalar
 * path's cast is undefined in C (NaN, or a value outside the integer type it
 * casts to), and the block sizes. The float16 kernel takes every float16
 * bit pattern.
 *
 * A Helium kernel converts and saturates every input with VCVT, so every
 * output is checked. A scalar build is checked where the cast is defined;
 * what it returns elsewhere is counted and reported on INFO lines. Each
 * output block is followed by GUARD untouched elements.
 */
#include "ARMCM55.h"
#include "dsp/support_functions.h"
#include "dsp/support_functions_f16.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "float_to_q_cases.h"

#if !defined(ARM_FLOAT16_SUPPORTED)
#error "float16 support is required"
#endif
#if defined(ARM_MATH_MVEF) != F2Q_HELIUM || defined(ARM_MATH_MVE_FLOAT16) != F2Q_HELIUM
#error "the image is not built for the path the runner names"
#endif
#if defined(ARM_MATH_ROUNDING) != F2Q_ROUNDING
#error "ARM_MATH_ROUNDING does not match the expected values"
#endif

#define GUARD 16U
#define F16_POOL 65536U
#define REPORT_LIMIT 6U
#ifndef F2Q_INFO_LIMIT
#define F2Q_INFO_LIMIT 2U
#endif

extern void regression_console_init(void);

static float32_t in32[F2Q_POOL];
static float16_t in16[F16_POOL];
static q7_t dst7[F2Q_MAX_N + GUARD];
static q15_t dst15[F2Q_MAX_N + GUARD];
static q31_t dst31[F2Q_MAX_N + GUARD];
static unsigned total_cases;
static unsigned failed_kernels;
static const char *current_kernel = "startup";

/* A fault would otherwise loop in the default handler until the runner's timeout. */
static void fault_report(const char *name)
{
    printf("FAIL: %s in %s (%s)\n", name, current_kernel, F2Q_IMAGE);
    exit(1);
}
void HardFault_Handler(void) { fault_report("HardFault"); }
void MemManage_Handler(void) { fault_report("MemManage"); }
void BusFault_Handler(void) { fault_report("BusFault"); }
void UsageFault_Handler(void) { fault_report("UsageFault"); }

static unsigned long in32_bits(uint32_t i)
{
    uint32_t bits;
    memcpy(&bits, &in32[i], sizeof(bits));
    return bits;
}

static unsigned long in16_bits(uint32_t i)
{
    return i;
}

/* One kernel over every block of the plan: n elements from start, start
 * advancing by the plan's step, and a last block ending at the pool's end. */
#define DEFINE_CHECK(NAME, KERNEL, TYPE, DST, SRC, POOL, PLAN, EXPECTED, UNDEFINED, IN_BITS, CANARY)           \
    static void NAME(void)                                                                                \
    {                                                                                                     \
        unsigned cases = 0, failed_cases = 0, failed = 0, reported = 0;                                   \
        unsigned unchecked = 0, differ = 0;                                                               \
        current_kernel = #KERNEL;                                                                         \
        for (unsigned p = 0; p < sizeof(PLAN) / sizeof(PLAN[0]); p++) {                                   \
            const uint32_t n = PLAN[p].n;                                                                 \
            uint32_t start = 0;                                                                           \
            for (;;) {                                                                                    \
                unsigned bad = 0;                                                                         \
                for (uint32_t i = 0; i < n; i++) {                                                        \
                    DST[i] = (TYPE)~EXPECTED[start + i];                                                  \
                }                                                                                         \
                for (uint32_t i = n; i < n + GUARD; i++) {                                                \
                    DST[i] = (TYPE)(CANARY);                                                              \
                }                                                                                         \
                KERNEL(&SRC[start], DST, n);                                                              \
                for (uint32_t i = 0; i < n; i++) {                                                        \
                    const int undefined = (UNDEFINED);                                                    \
                    if (DST[i] == EXPECTED[start + i]) {                                                  \
                        unchecked += (unsigned)(!F2Q_HELIUM && undefined);                                \
                        continue;                                                                         \
                    }                                                                                     \
                    if (!F2Q_HELIUM && undefined) {                                                       \
                        unchecked++;                                                                      \
                        if (differ++ < F2Q_INFO_LIMIT) {                                                  \
                            printf("INFO: " #KERNEL " in=0x%08lX undefined in C: got %ld, VCVT gives %ld\n", \
                                   IN_BITS(start + i), (long)DST[i], (long)EXPECTED[start + i]);          \
                        }                                                                                 \
                        continue;                                                                         \
                    }                                                                                     \
                    if (reported++ < REPORT_LIMIT) {                                                      \
                        printf("FAIL: " #KERNEL " n=%u start=%u i=%u in=0x%08lX got %ld expected %ld\n",  \
                               (unsigned)n, (unsigned)start, (unsigned)i, IN_BITS(start + i),             \
                               (long)DST[i], (long)EXPECTED[start + i]);                                  \
                    }                                                                                     \
                    bad++;                                                                                \
                }                                                                                         \
                for (uint32_t i = n; i < n + GUARD; i++) {                                                \
                    if (DST[i] != (TYPE)(CANARY)) {                                                       \
                        if (reported++ < REPORT_LIMIT) {                                                  \
                            printf("FAIL: " #KERNEL " n=%u start=%u wrote past the output (element %u)\n", \
                                   (unsigned)n, (unsigned)start, (unsigned)i);                            \
                        }                                                                                 \
                        bad++;                                                                            \
                        break;                                                                            \
                    }                                                                                     \
                }                                                                                         \
                cases++;                                                                                  \
                failed += bad;                                                                            \
                failed_cases += (bad != 0U);                                                              \
                if (start + n >= (POOL)) {                                                                \
                    break;                                                                                \
                }                                                                                         \
                start += PLAN[p].step;                                                                    \
                if (start + n > (POOL)) {                                                                 \
                    start = (POOL) - n;                                                                   \
                }                                                                                         \
            }                                                                                             \
        }                                                                                                 \
        total_cases += cases;                                                                             \
        if (unchecked) {                                                                                  \
            printf("INFO: " #KERNEL " %u elements undefined in C not checked, %u differ from VCVT\n",     \
                   unchecked, differ);                                                                    \
        }                                                                                                 \
        if (failed_cases) {                                                                               \
            printf("FAIL: " #KERNEL " %u of %u cases (%u elements)\n", failed_cases, cases, failed);      \
            failed_kernels++;                                                                             \
        }                                                                                                 \
    }

DEFINE_CHECK(check_q7, arm_float_to_q7, q7_t, dst7, in32, F2Q_POOL, F2Q_PLAN, F2Q_EXPECTED_Q7,
             F2Q_UNDEFINED[start + i] & 1U, in32_bits, 0x5A)
DEFINE_CHECK(check_q15, arm_float_to_q15, q15_t, dst15, in32, F2Q_POOL, F2Q_PLAN, F2Q_EXPECTED_Q15,
             F2Q_UNDEFINED[start + i] & 2U, in32_bits, 0x5A5A)
DEFINE_CHECK(check_q31, arm_float_to_q31, q31_t, dst31, in32, F2Q_POOL, F2Q_PLAN, F2Q_EXPECTED_Q31,
             F2Q_UNDEFINED[start + i] & 4U, in32_bits, 0x5A5A5A5A)
DEFINE_CHECK(check_f16, arm_f16_to_q15, q15_t, dst15, in16, F16_POOL, F2Q_PLAN_F16, F2Q_EXPECTED_F16,
             (F2Q_UNDEFINED_F16[(start + i) >> 3] >> ((start + i) & 7U)) & 1U, in16_bits, 0x5A5A)

int main(void)
{
    regression_console_init();
    memcpy(in32, F2Q_IN, sizeof(in32));
    for (uint32_t i = 0; i < F16_POOL; i++) {
        const uint16_t bits = (uint16_t)i;
        memcpy(&in16[i], &bits, sizeof(bits));
    }
    check_q7();
    check_q15();
    check_q31();
    check_f16();
    if (failed_kernels) {
        printf("FAIL: %u of 4 kernels (%s)\n", failed_kernels, F2Q_IMAGE);
        return 1;
    }
    printf("PASS: %u float-to-Q cases (%s)\n", total_cases, F2Q_IMAGE);
    return 0;
}
