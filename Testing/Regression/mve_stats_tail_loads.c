/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: eighteen Helium statistics kernels read no element past the source in their last partial
 * vector: arm_absmin, arm_absmin_no_idx, arm_min_no_idx and arm_max_no_idx for q7, q15 and q31,
 * arm_absmin_no_idx_f32 and arm_absmax_no_idx_f32, arm_absmin_no_idx_f16, arm_absmax_f16, arm_absmax_no_idx_f16 and
 * arm_min_f16. For n = 1 to two vectors, and for arm_absmin_q7 also 255, 256, 257 and 300 (its path above 256
 * elements), the source ends at an MPU guard; a fault in the guard is recovered and reported. Each source has one
 * extreme element, first or last, so that the result depends on the partial vector or on its zeroed lanes not
 * winning; value and index are compared exactly.
 */
#include "ARMCM55.h"
#include "dsp/statistics_functions.h"
#include "dsp/statistics_functions_f16.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#if !defined(ARM_MATH_MVEI) || !defined(ARM_MATH_MVEF) || !defined(ARM_MATH_MVE_FLOAT16) || \
    defined(ARM_MATH_AUTOVECTORIZE)
#error This regression requires the handwritten MVE kernels.
#endif

#define BUFFER_BYTES 320U /* 300 q7 elements, rounded up to the MPU granule */
#define GUARD_BYTES REGRESSION_GUARD_BYTES(BUFFER_BYTES)

extern void regression_console_init(void);

static unsigned char arena[BUFFER_BYTES + GUARD_BYTES] __ALIGNED(32);
#define GUARD ((uintptr_t)arena + BUFFER_BYTES)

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

enum kind { ABSMIN, ABSMAX, MIN, MAX };

/* Source value k of element i: one extreme at index pos, the others strictly less extreme and away from the
 * type's most negative value. Returns the expected result. */
static int64_t fill(int64_t *k, unsigned n, unsigned pos, enum kind kind, int64_t m)
{
    for (unsigned i = 0; i < n; ++i)
    {
        const uint32_t h = (i + 1U) * 2654435761U ^ n * 40503U ^ pos * 97U;
        const int64_t neg = (h >> 31) ? -1 : 1;
        const uint32_t r = h >> 3;
        switch (kind)
        {
        case ABSMIN:
            k[i] = neg * (2 + (int64_t)(r % (uint32_t)(m - 1)));
            break;
        case ABSMAX:
            k[i] = neg * (1 + (int64_t)(r % (uint32_t)(m - 1)));
            break;
        default:
            k[i] = neg * (int64_t)(r % (uint32_t)m);
            break;
        }
    }
    switch (kind)
    {
    case ABSMIN:
        k[pos] = (n & 1U) ? -1 : 1;
        return 1;
    case ABSMAX:
        k[pos] = (n & 1U) ? -m : m;
        return m;
    case MIN:
        k[pos] = -m;
        return -m;
    default:
        k[pos] = m;
        return m;
    }
}

static int64_t values[300];

/* NAME: kernel; T: element type; SCALE: value of one step of k; M: largest |k|; CALL: the call, writing res and,
 * for kernels with an index, idx. */
#define DEFINE_RUN(NAME, T, KIND, SCALE, M, HAS_INDEX, CALL)                                             \
    static void run_##NAME(unsigned n)                                                                   \
    {                                                                                                    \
        for (unsigned last = 0; last < 2U; ++last)                                                       \
        {                                                                                                \
            const unsigned pos = last ? n - 1U : 0U;                                                     \
            T *src = (T *)GUARD - n, res, ref;                                                           \
            uint32_t idx = 0xFFFFFFFFU;                                                                  \
            const char *what = NULL;                                                                     \
            const int64_t e = fill(values, n, pos, KIND, (M));                                           \
            for (unsigned i = 0; i < n; ++i)                                                             \
                src[i] = (T)((double)values[i] * (SCALE));                                               \
            ref = (T)((double)e * (SCALE));                                                              \
            memset(&res, 0x5a, sizeof(res));                                                             \
            faulted = 0;                                                                                 \
            if (setjmp(recover_env) == 0)                                                                \
            {                                                                                            \
                protect_guard();                                                                         \
                CALL;                                                                                    \
            }                                                                                            \
            ARM_MPU_Disable();                                                                           \
            ++cases;                                                                                     \
            if (faulted)                                                                                 \
                what = "read past its end";                                                              \
            else if (memcmp(&res, &ref, sizeof(T)))                                                      \
                what = "result differs";                                                                 \
            else if ((HAS_INDEX) && idx != pos)                                                          \
                what = "index differs";                                                                  \
            if (what)                                                                                    \
            {                                                                                            \
                ++failures;                                                                              \
                printf("FAIL: " #NAME " n=%u %s %s\n", n, last ? "last" : "first", what);                \
            }                                                                                            \
        }                                                                                                \
    }

#define Q7_M 100
#define Q15_M 30000
#define Q31_M 2000000000
#define F_M 1000
#define F_SCALE 0.125

DEFINE_RUN(arm_absmin_q7, q7_t, ABSMIN, 1.0, Q7_M, 1, arm_absmin_q7(src, n, &res, &idx))
DEFINE_RUN(arm_absmin_no_idx_q7, q7_t, ABSMIN, 1.0, Q7_M, 0, arm_absmin_no_idx_q7(src, n, &res))
DEFINE_RUN(arm_min_no_idx_q7, q7_t, MIN, 1.0, Q7_M, 0, arm_min_no_idx_q7(src, n, &res))
DEFINE_RUN(arm_max_no_idx_q7, q7_t, MAX, 1.0, Q7_M, 0, arm_max_no_idx_q7(src, n, &res))
DEFINE_RUN(arm_absmin_q15, q15_t, ABSMIN, 1.0, Q15_M, 1, arm_absmin_q15(src, n, &res, &idx))
DEFINE_RUN(arm_absmin_no_idx_q15, q15_t, ABSMIN, 1.0, Q15_M, 0, arm_absmin_no_idx_q15(src, n, &res))
DEFINE_RUN(arm_min_no_idx_q15, q15_t, MIN, 1.0, Q15_M, 0, arm_min_no_idx_q15(src, n, &res))
DEFINE_RUN(arm_max_no_idx_q15, q15_t, MAX, 1.0, Q15_M, 0, arm_max_no_idx_q15(src, n, &res))
DEFINE_RUN(arm_absmin_q31, q31_t, ABSMIN, 1.0, Q31_M, 1, arm_absmin_q31(src, n, &res, &idx))
DEFINE_RUN(arm_absmin_no_idx_q31, q31_t, ABSMIN, 1.0, Q31_M, 0, arm_absmin_no_idx_q31(src, n, &res))
DEFINE_RUN(arm_min_no_idx_q31, q31_t, MIN, 1.0, Q31_M, 0, arm_min_no_idx_q31(src, n, &res))
DEFINE_RUN(arm_max_no_idx_q31, q31_t, MAX, 1.0, Q31_M, 0, arm_max_no_idx_q31(src, n, &res))
DEFINE_RUN(arm_absmin_no_idx_f32, float32_t, ABSMIN, F_SCALE, F_M, 0, arm_absmin_no_idx_f32(src, n, &res))
DEFINE_RUN(arm_absmax_no_idx_f32, float32_t, ABSMAX, F_SCALE, F_M, 0, arm_absmax_no_idx_f32(src, n, &res))
DEFINE_RUN(arm_absmin_no_idx_f16, float16_t, ABSMIN, F_SCALE, F_M, 0, arm_absmin_no_idx_f16(src, n, &res))
DEFINE_RUN(arm_absmax_f16, float16_t, ABSMAX, F_SCALE, F_M, 1, arm_absmax_f16(src, n, &res, &idx))
DEFINE_RUN(arm_absmax_no_idx_f16, float16_t, ABSMAX, F_SCALE, F_M, 0, arm_absmax_no_idx_f16(src, n, &res))
DEFINE_RUN(arm_min_f16, float16_t, MIN, F_SCALE, F_M, 1, arm_min_f16(src, n, &res, &idx))

#define SWEEP(NAME, LANES)                                                                               \
    for (unsigned n = 1; n <= 2U * (LANES); ++n)                                                         \
        run_##NAME(n);

int main(void)
{
    static const unsigned long_q7[] = {255U, 256U, 257U, 300U};
    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    SWEEP(arm_absmin_q7, 16U)
    for (unsigned k = 0; k < sizeof(long_q7) / sizeof(long_q7[0]); ++k)
        run_arm_absmin_q7(long_q7[k]);
    SWEEP(arm_absmin_no_idx_q7, 16U)
    SWEEP(arm_min_no_idx_q7, 16U)
    SWEEP(arm_max_no_idx_q7, 16U)
    SWEEP(arm_absmin_q15, 8U)
    SWEEP(arm_absmin_no_idx_q15, 8U)
    SWEEP(arm_min_no_idx_q15, 8U)
    SWEEP(arm_max_no_idx_q15, 8U)
    SWEEP(arm_absmin_q31, 4U)
    SWEEP(arm_absmin_no_idx_q31, 4U)
    SWEEP(arm_min_no_idx_q31, 4U)
    SWEEP(arm_max_no_idx_q31, 4U)
    SWEEP(arm_absmin_no_idx_f32, 4U)
    SWEEP(arm_absmax_no_idx_f32, 4U)
    SWEEP(arm_absmin_no_idx_f16, 8U)
    SWEEP(arm_absmax_f16, 8U)
    SWEEP(arm_absmax_no_idx_f16, 8U)
    SWEEP(arm_min_f16, 8U)
    if (failures == 0)
        printf("PASS: %u MVE statistics tail-load cases\n", cases);
    return failures != 0;
}
