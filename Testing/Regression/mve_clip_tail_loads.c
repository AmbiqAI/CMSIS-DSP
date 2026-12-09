/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the Helium arm_clip_q7, _q15, _q31, _f32 and _f16 read no element past the source. The
 * kernels load one vector ahead of the one they clip. For n = 0 to three vectors and 64, 100, 255 and 257
 * elements, the source ends at an MPU guard; a fault in the guard is recovered and reported. The output is
 * compared bit for bit with a scalar clip, and the elements around it must keep their canary.
 */
#include "ARMCM55.h"
#include "dsp/basic_math_functions.h"
#include "dsp/basic_math_functions_f16.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#if !defined(ARM_MATH_MVEI) || !defined(ARM_MATH_MVEF) || !defined(ARM_MATH_MVE_FLOAT16) || \
    defined(ARM_MATH_AUTOVECTORIZE)
#error This regression requires the handwritten MVE kernels.
#endif

#define MAX_N 257U
#define BUFFER_BYTES 1056U /* 257 32-bit elements, rounded up to the MPU granule */
#define GUARD_BYTES REGRESSION_GUARD_BYTES(BUFFER_BYTES)
#define CANARY 0x2aU

extern void regression_console_init(void);

static unsigned char arena[BUFFER_BYTES + GUARD_BYTES] __ALIGNED(32);
#define GUARD ((uintptr_t)arena + BUFFER_BYTES)
static unsigned char out[(MAX_N + 2U) * 4U] __ALIGNED(16);

static jmp_buf recover_env;
static volatile unsigned faulted;
static unsigned cases, failures;

static void recover(void)
{
    longjmp(recover_env, 1);
}

/* Return into recover(), without the ICI/IT/ECI state of the abandoned instruction. */
void memmanage_c(uint32_t *frame)
{
    const uint32_t cfsr = SCB->CFSR, address = SCB->MMFAR;
    ARM_MPU_Disable();
    if (!(cfsr & SCB_CFSR_MMARVALID_Msk) || address - GUARD >= GUARD_BYTES)
    {
        printf("FAIL: fault outside the guard, CFSR 0x%08lx, pc 0x%08lx\n", (unsigned long)cfsr,
               (unsigned long)frame[6]);
        exit(1);
    }
    SCB->CFSR = cfsr;
    faulted = 1;
    frame[6] = (uint32_t)recover & ~1U;
    frame[7] = (frame[7] & ~0x0600FC00U) | xPSR_T_Msk;
}

__attribute__((naked)) void MemManage_Handler(void)
{
    __asm volatile(
        "tst lr, #4\n"
        "ite eq\n"
        "mrseq r0, msp\n"
        "mrsne r0, psp\n"
        "b memmanage_c\n");
}

static void protect_guard(void)
{
    ARM_MPU_Disable();
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    /* Map everything except the guard. No background map. */
    ARM_MPU_SetRegion(0, ARM_MPU_RBAR(0, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(GUARD - 1U, 0));
    ARM_MPU_SetRegion(1, ARM_MPU_RBAR(GUARD + GUARD_BYTES, ARM_MPU_SH_NON, 0, 1, 0),
                      ARM_MPU_RLAR(UINT32_MAX, 0));
    ARM_MPU_Enable(0);
}

static const unsigned extra[] = {64U, 100U, 255U, 257U};

/* T: element type; LANES: elements per vector; RANGE: source magnitude, beyond both bounds. */
#define DEFINE_RUN(TAG, T, LANES, RANGE)                                                                 \
    static void run_##TAG(unsigned n)                                                                    \
    {                                                                                                    \
        const T low = (T)(-0.6 * (RANGE)), high = (T)(0.5 * (RANGE));                                    \
        T *src = (T *)GUARD - n, *dst = (T *)out + 1;                                                    \
        const char *what = NULL;                                                                         \
        for (unsigned i = 0; i < n; ++i)                                                                 \
            src[i] = (T)((double)(RANGE) * ((double)((int)((i * 37U + 5U) % 41U) - 20) / 20.0));         \
        memset(out, CANARY, sizeof(out));                                                                \
        faulted = 0;                                                                                     \
        if (setjmp(recover_env) == 0)                                                                    \
        {                                                                                                \
            protect_guard();                                                                             \
            arm_clip_##TAG(src, dst, low, high, n);                                                      \
        }                                                                                                \
        ARM_MPU_Disable();                                                                               \
        ++cases;                                                                                         \
        if (faulted)                                                                                     \
            what = "read past its end";                                                                  \
        for (unsigned i = 0; !what && i < sizeof(T); ++i)                                                \
            if (out[i] != CANARY || out[(n + 1U) * sizeof(T) + i] != CANARY)                             \
                what = "wrote outside the output";                                                       \
        for (unsigned i = 0; !what && i < n; ++i)                                                        \
        {                                                                                                \
            const T r = src[i] < low ? low : (src[i] > high ? high : src[i]);                            \
            if (memcmp(&dst[i], &r, sizeof(T)))                                                          \
                what = "result differs from the scalar clip";                                            \
        }                                                                                                \
        if (what)                                                                                        \
        {                                                                                                \
            ++failures;                                                                                  \
            printf("FAIL: arm_clip_" #TAG " n=%u %s\n", n, what);                                        \
        }                                                                                                \
    }                                                                                                    \
    static void sweep_##TAG(void)                                                                        \
    {                                                                                                    \
        for (unsigned n = 0; n <= 3U * (LANES); ++n)                                                     \
            run_##TAG(n);                                                                                \
        for (unsigned k = 0; k < sizeof(extra) / sizeof(extra[0]); ++k)                                  \
            run_##TAG(extra[k]);                                                                         \
    }

DEFINE_RUN(q7, q7_t, 16U, 120)
DEFINE_RUN(q15, q15_t, 8U, 30000)
DEFINE_RUN(q31, q31_t, 4U, 2000000000.0)
DEFINE_RUN(f32, float32_t, 4U, 3.0)
DEFINE_RUN(f16, float16_t, 8U, 3.0)

int main(void)
{
    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    sweep_q7();
    sweep_q15();
    sweep_q31();
    sweep_f32();
    sweep_f16();
    if (failures == 0)
        printf("PASS: %u MVE clip tail-load cases\n", cases);
    return failures != 0;
}
