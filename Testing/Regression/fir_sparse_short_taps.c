/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Corstone-300 regression: arm_fir_sparse_f32, _q31, _q15 and _q7 with 0 to 4 taps, three calls per instance,
 * against the plain C model of run_fir_sparse_short_taps.py. The coefficients and the tap delays each end at an
 * MPU guard, so a read of pCoeffs[numTaps] or pTapDelay[numTaps] faults; the fault is recovered and reported.
 * With one tap the upstream kernels read the second coefficient and delay and run the tap loop 2^32 - 1 times;
 * with none they read the first. A 0-tap call must write nothing and leave stateIndex at 0. dst, scratch and
 * state are surrounded by canaries.
 */
#include "ARMCM55.h"
#include "dsp/filtering_functions.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#ifndef SPARSE_IMAGE
#error SPARSE_IMAGE must name the image
#endif

#define CALLS 3U
#define PAD 8U
#define MAX_TAPS 4U
#define MAX_DELAY 12U
#define MAX_BLOCK 17U
#define REGION_BYTES 32U
#define GUARD_BYTES REGRESSION_GUARD_BYTES(16U)

typedef struct
{
    uint32_t taps;
    uint32_t block;
    uint32_t data; /* coefficients, then inputs, then outputs */
    uint32_t delays;
} sparse_case_t;

#include "fir_sparse_cases.h"

extern void regression_console_init(void);

/* coefficients | guard | tap delays | guard */
static unsigned char arena[2U * (REGION_BYTES + GUARD_BYTES)] __ALIGNED(32);
#define COEFF_GUARD ((uintptr_t)arena + REGION_BYTES)
#define DELAY_GUARD (COEFF_GUARD + GUARD_BYTES + REGION_BYTES)

static jmp_buf recover_env;
static volatile unsigned faulted;
static unsigned cases, failures;

static void recover(void)
{
    longjmp(recover_env, 1);
}

void memmanage_c(uint32_t *frame)
{
    const uint32_t cfsr = SCB->CFSR, address = SCB->MMFAR;
    ARM_MPU_Disable();
    if (!(cfsr & SCB_CFSR_MMARVALID_Msk) ||
        (address - COEFF_GUARD >= GUARD_BYTES && address - DELAY_GUARD >= GUARD_BYTES))
    {
        printf("FAIL: fault outside the guards, CFSR 0x%08lx, pc 0x%08lx\n", (unsigned long)cfsr,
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

static void protect_guards(void)
{
    ARM_MPU_Disable();
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    ARM_MPU_SetRegion(0, ARM_MPU_RBAR(0, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(COEFF_GUARD - 1U, 0));
    ARM_MPU_SetRegion(1, ARM_MPU_RBAR(COEFF_GUARD + GUARD_BYTES, ARM_MPU_SH_NON, 0, 1, 0),
                      ARM_MPU_RLAR(DELAY_GUARD - 1U, 0));
    ARM_MPU_SetRegion(2, ARM_MPU_RBAR(DELAY_GUARD + GUARD_BYTES, ARM_MPU_SH_NON, 0, 1, 0),
                      ARM_MPU_RLAR(UINT32_MAX, 0));
    ARM_MPU_Enable(0);
}

#define CANARY 0x5A

static int untouched(const void *buffer, size_t bytes)
{
    const unsigned char *p = buffer;
    for (size_t i = 0; i < bytes; ++i)
        if (p[i] != CANARY)
            return 0;
    return 1;
}

static int zero(const void *buffer, size_t bytes)
{
    const unsigned char *p = buffer;
    for (size_t i = 0; i < bytes; ++i)
        if (p[i] != 0U)
            return 0;
    return 1;
}

/* CALL(S, src, dst) runs one block through the kernel of the type. */
#define DEFINE_RUN(TYPE, SUF, NAME, CASES, COUNT, DATA, CALL, SCRATCH_OUT)                                            \
    static void run_##SUF(void)                                                                                       \
    {                                                                                                                 \
        static TYPE state[PAD + MAX_DELAY + MAX_BLOCK + PAD], src[MAX_BLOCK], dst[PAD + MAX_BLOCK + PAD];             \
        static TYPE scratch[PAD + MAX_BLOCK + PAD];                                                                   \
        static q31_t scratch_out[PAD + MAX_BLOCK + PAD];                                                              \
        for (unsigned c = 0; c < COUNT; ++c)                                                                          \
        {                                                                                                             \
            const sparse_case_t *k = &CASES[c];                                                                       \
            const TYPE *coefs = &DATA[k->data];                                                                       \
            const TYPE *x = coefs + k->taps, *y = x + CALLS * k->block;                                               \
            TYPE *pc = (TYPE *)COEFF_GUARD - k->taps;                                                                 \
            int32_t *pd = (int32_t *)DELAY_GUARD - k->taps;                                                           \
            const uint32_t span = MAX_DELAY + k->block;                                                               \
            arm_fir_sparse_instance_##SUF S;                                                                          \
            int bad = 0;                                                                                              \
            memcpy(pc, coefs, k->taps * sizeof(TYPE));                                                                \
            memcpy(pd, &DELAYS[k->delays], k->taps * sizeof(int32_t));                                                \
            memset(state, CANARY, sizeof(state));                                                                     \
            arm_fir_sparse_init_##SUF(&S, (uint16_t)k->taps, pc, &state[PAD], pd, (uint16_t)MAX_DELAY, k->block);     \
            ++cases;                                                                                                  \
            for (unsigned call = 0; call < CALLS && !bad; ++call)                                                     \
            {                                                                                                         \
                memcpy(src, &x[call * k->block], k->block * sizeof(TYPE));                                            \
                memset(dst, CANARY, sizeof(dst));                                                                     \
                memset(scratch, CANARY, sizeof(scratch));                                                             \
                memset(scratch_out, CANARY, sizeof(scratch_out));                                                     \
                faulted = 0;                                                                                          \
                if (setjmp(recover_env) == 0)                                                                         \
                {                                                                                                     \
                    protect_guards();                                                                                 \
                    CALL;                                                                                             \
                }                                                                                                     \
                ARM_MPU_Disable();                                                                                    \
                if (faulted)                                                                                          \
                {                                                                                                     \
                    printf("FAIL: " NAME " case=%u taps=%lu block=%lu call=%u read past the coefficients or "         \
                           "delays\n", c, (unsigned long)k->taps, (unsigned long)k->block, call);                     \
                    bad = 1;                                                                                          \
                    break;                                                                                            \
                }                                                                                                     \
                if (!untouched(state, PAD * sizeof(TYPE)) ||                                                          \
                    !untouched(&state[PAD + span], (MAX_DELAY + MAX_BLOCK + PAD - span) * sizeof(TYPE)) ||            \
                    !untouched(dst, PAD * sizeof(TYPE)) ||                                                            \
                    !untouched(&dst[PAD + k->block], (MAX_BLOCK + PAD - k->block) * sizeof(TYPE)) ||                  \
                    !untouched(scratch, PAD * sizeof(TYPE)) ||                                                        \
                    !untouched(&scratch[PAD + k->block], (MAX_BLOCK + PAD - k->block) * sizeof(TYPE)) ||              \
                    !untouched(scratch_out, PAD * sizeof(q31_t)) ||                                                   \
                    !untouched(&scratch_out[PAD + k->block], (MAX_BLOCK + PAD - k->block) * sizeof(q31_t)) ||         \
                    (!(SCRATCH_OUT) && !untouched(scratch_out, sizeof(scratch_out))))                                 \
                {                                                                                                     \
                    printf("FAIL: " NAME " case=%u taps=%lu block=%lu call=%u wrote outside its buffers\n", c,        \
                           (unsigned long)k->taps, (unsigned long)k->block, call);                                    \
                    bad = 1;                                                                                          \
                }                                                                                                     \
                else if (k->taps == 0U)                                                                               \
                {                                                                                                     \
                    if (S.stateIndex != 0U || !zero(&state[PAD], span * sizeof(TYPE)) ||                              \
                        !untouched(&dst[PAD], k->block * sizeof(TYPE)) ||                                             \
                        !untouched(&scratch[PAD], k->block * sizeof(TYPE)) ||                                         \
                        !untouched(&scratch_out[PAD], k->block * sizeof(q31_t)))                                      \
                    {                                                                                                 \
                        printf("FAIL: " NAME " case=%u taps=0 block=%lu call=%u was not a no-op\n", c,                \
                               (unsigned long)k->block, call);                                                        \
                        bad = 1;                                                                                      \
                    }                                                                                                 \
                }                                                                                                     \
                else if (memcmp(&dst[PAD], &y[call * k->block], k->block * sizeof(TYPE)) != 0)                        \
                {                                                                                                     \
                    unsigned j = 0;                                                                                   \
                    while (memcmp(&dst[PAD + j], &y[call * k->block + j], sizeof(TYPE)) == 0)                         \
                        ++j;                                                                                          \
                    printf("FAIL: " NAME " case=%u taps=%lu block=%lu call=%u out=%u differs from plain C\n", c,      \
                           (unsigned long)k->taps, (unsigned long)k->block, call, j);                                 \
                    bad = 1;                                                                                          \
                }                                                                                                     \
            }                                                                                                         \
            failures += (unsigned)bad;                                                                                \
        }                                                                                                             \
    }

DEFINE_RUN(float32_t, f32, "f32", F32_CASES, F32_CASE_COUNT, F32_DATA,
           arm_fir_sparse_f32(&S, src, &dst[PAD], &scratch[PAD], k->block), 0)
DEFINE_RUN(q31_t, q31, "q31", Q31_CASES, Q31_CASE_COUNT, Q31_DATA,
           arm_fir_sparse_q31(&S, src, &dst[PAD], &scratch[PAD], k->block), 0)
DEFINE_RUN(q15_t, q15, "q15", Q15_CASES, Q15_CASE_COUNT, Q15_DATA,
           arm_fir_sparse_q15(&S, src, &dst[PAD], &scratch[PAD], &scratch_out[PAD], k->block), 1)
DEFINE_RUN(q7_t, q7, "q7", Q7_CASES, Q7_CASE_COUNT, Q7_DATA,
           arm_fir_sparse_q7(&S, src, &dst[PAD], &scratch[PAD], &scratch_out[PAD], k->block), 1)

int main(void)
{
    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    run_f32();
    run_q31();
    run_q15();
    run_q7();
    if (failures == 0U)
        printf("PASS: %u sparse FIR cases, %u calls each (%s)\n", cases, CALLS, SPARSE_IMAGE);
    else
        printf("FAIL: %u sparse FIR cases (%s)\n", failures, SPARSE_IMAGE);
    return failures != 0U;
}
