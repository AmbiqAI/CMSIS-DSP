/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the Helium arm_gaussian_naive_bayes_predict_f32 and _f16 read no element past the
 * input, theta and sigma. Each of the three buffers in turn ends at an MPU guard, for every vectorDimension
 * below two vectors that leaves a partial one; a fault in the guard is recovered and reported. The classes
 * differ in their last element only, so the predicted class depends on the partial vector.
 */
#include "ARMCM55.h"
#include "dsp/bayes_functions.h"
#include "dsp/bayes_functions_f16.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>

#include "regression_checks.h"

#if !defined(ARM_MATH_MVEF) || !defined(ARM_MATH_MVE_FLOAT16) || defined(ARM_MATH_AUTOVECTORIZE)
#error This regression requires the handwritten MVE float kernels.
#endif

#define CLASSES 2U
#define BUFFER_BYTES 64U /* two rows of 15 float16 or 7 float32, rounded up to the MPU granule */
#define GUARD_BYTES REGRESSION_GUARD_BYTES(BUFFER_BYTES)

extern void regression_console_init(void);

enum { INPUT, THETA, SIGMA, BUFFERS };
static const char *const names[BUFFERS] = {"input", "theta", "sigma"};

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

#define DEFINE_RUN(TYPE, FLOAT, LANES)                                                                   \
    static void run_##TYPE(unsigned dim, unsigned guarded)                                               \
    {                                                                                                    \
        static FLOAT plain[BUFFERS][CLASSES * 2U * LANES], probabilities[CLASSES], temp[CLASSES];        \
        static const FLOAT priors[CLASSES] = {0.5f, 0.5f};                                               \
        static volatile uint32_t predicted;                                                              \
        FLOAT *p[BUFFERS] = {plain[INPUT], plain[THETA], plain[SIGMA]};                                  \
        p[guarded] = (FLOAT *)GUARD - (guarded == INPUT ? dim : CLASSES * dim);                          \
        for (unsigned i = 0; i < dim; ++i)                                                               \
            p[INPUT][i] = i == dim - 1U ? 4.0f : 0.0f;                                                   \
        for (unsigned i = 0; i < CLASSES * dim; ++i)                                                     \
        {                                                                                                \
            p[THETA][i] = i == CLASSES * dim - 1U ? 4.0f : 0.0f;                                         \
            p[SIGMA][i] = 1.0f;                                                                          \
        }                                                                                                \
        const arm_gaussian_naive_bayes_instance_##TYPE S = {dim, CLASSES, p[THETA], p[SIGMA], priors,    \
                                                            0.001f};                                     \
        faulted = 0;                                                                                     \
        if (setjmp(recover_env) == 0)                                                                    \
        {                                                                                                \
            protect_guard();                                                                             \
            predicted = arm_gaussian_naive_bayes_predict_##TYPE(&S, p[INPUT], probabilities, temp);      \
        }                                                                                                \
        ARM_MPU_Disable();                                                                               \
        ++cases;                                                                                         \
        if (faulted || predicted != CLASSES - 1U)                                                        \
        {                                                                                                \
            ++failures;                                                                                  \
            printf("FAIL: " #TYPE " vectorDimension=%u %s %s\n", dim, names[guarded],                    \
                   faulted ? "read past its end" : "case predicts the wrong class");                     \
        }                                                                                                \
    }

DEFINE_RUN(f32, float32_t, 4U)
DEFINE_RUN(f16, float16_t, 8U)

int main(void)
{
    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    for (unsigned guarded = 0; guarded < BUFFERS; ++guarded)
    {
        for (unsigned dim = 1; dim < 8U; ++dim)
            if (dim % 4U)
                run_f32(dim, guarded);
        for (unsigned dim = 1; dim < 16U; ++dim)
            if (dim % 8U)
                run_f16(dim, guarded);
    }
    if (failures == 0)
        printf("PASS: %u Gaussian Bayes tail cases\n", cases);
    return failures != 0;
}
