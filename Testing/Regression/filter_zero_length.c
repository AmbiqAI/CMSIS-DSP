/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Corstone-300 regression: biquad cascades with no stage and FIR filters with no tap.
 *
 * A processing case initializes its instance with 0 stages or taps and runs one block: it must return without a
 * fault and leave the source, destination and state as they were. The void FIR inits, given 0 taps and a block
 * size of 0, must write nothing; the inits that return a status must return ARM_MATH_ARGUMENT_ERROR for 0 taps and
 * leave the instance and the state alone. The state, source and destination sit between MPU guards and the
 * coefficient pointer points into one, so the runaway loops of the upstream kernels fault; a fault, or a case that
 * does not return within the SysTick budget, is recovered and reported.
 */
#include "ARMCM55.h"
#include "dsp/filtering_functions.h"
#include "dsp/filtering_functions_f16.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#ifndef ZERO_IMAGE
#error ZERO_IMAGE must name the image
#endif

#define REGION_BYTES 256U
#define GUARD_BYTES REGRESSION_GUARD_BYTES(16U)
#define CANARY 0xA5U
#define TICK_LIMIT 8U

extern void regression_console_init(void);

/* guard | state | guard | source | guard | destination | guard */
static unsigned char arena[4U * GUARD_BYTES + 3U * REGION_BYTES] __ALIGNED(32);
#define GUARD(i) ((uintptr_t)arena + (i) * (GUARD_BYTES + REGION_BYTES))
#define REGION(i) ((void *)(GUARD(i) + GUARD_BYTES))
#define STATE REGION(0)
#define SRC REGION(1)
#define DST REGION(2)
#define COEFFS ((const void *)GUARD(3))

static unsigned char snapshot[sizeof(arena)];
static unsigned char instance_before[64];
static jmp_buf recover_env;
static volatile const char *fault_reason;
static volatile unsigned running, ticks;
static unsigned cases, failures;

static void recover(void)
{
    longjmp(recover_env, 1);
}

/* Return into recover(), without the ICI/IT/ECI state of the abandoned instruction. */
void fault_c(uint32_t *frame, uint32_t reason)
{
    static const char *const reasons[] = {"memory fault", "bus fault", "usage fault", "timeout"};
    const uint32_t cfsr = SCB->CFSR;
    ARM_MPU_Disable();
    if (!running)
    {
        printf("FAIL: %s outside a case, CFSR 0x%08lx, pc 0x%08lx\n", reasons[reason], (unsigned long)cfsr,
               (unsigned long)frame[6]);
        exit(1);
    }
    SCB->CFSR = cfsr;
    running = 0;
    fault_reason = reasons[reason];
    frame[6] = (uint32_t)recover & ~1U;
    frame[7] = (frame[7] & ~0x0600FC00U) | xPSR_T_Msk;
}

#define FAULT_HANDLER(NAME, REASON)                                                                                  \
    __attribute__((naked)) void NAME(void)                                                                           \
    {                                                                                                                \
        __asm volatile("tst lr, #4\n"                                                                                \
                       "ite eq\n"                                                                                    \
                       "mrseq r0, msp\n"                                                                             \
                       "mrsne r0, psp\n"                                                                             \
                       "movs r1, #" #REASON "\n"                                                                     \
                       "b fault_c\n");                                                                               \
    }

FAULT_HANDLER(MemManage_Handler, 0)
FAULT_HANDLER(BusFault_Handler, 1)
FAULT_HANDLER(UsageFault_Handler, 2)

void systick_c(uint32_t *frame)
{
    if (running && ++ticks > TICK_LIMIT)
        fault_c(frame, 3U);
}

__attribute__((naked)) void SysTick_Handler(void)
{
    __asm volatile("tst lr, #4\n"
                   "ite eq\n"
                   "mrseq r0, msp\n"
                   "mrsne r0, psp\n"
                   "b systick_c\n");
}

void HardFault_Handler(void)
{
    printf("FAIL: hard fault, HFSR 0x%08lx\n", (unsigned long)SCB->HFSR);
    exit(1);
}

static void protect(void)
{
    ARM_MPU_Disable();
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    ARM_MPU_SetRegion(0, ARM_MPU_RBAR(0, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(GUARD(0) - 1U, 0));
    for (uint32_t i = 0; i < 3U; ++i)
        ARM_MPU_SetRegion(i + 1U, ARM_MPU_RBAR(GUARD(i) + GUARD_BYTES, ARM_MPU_SH_NON, 0, 1, 0),
                          ARM_MPU_RLAR(GUARD(i + 1U) - 1U, 0));
    ARM_MPU_SetRegion(4, ARM_MPU_RBAR(GUARD(3) + GUARD_BYTES, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(UINT32_MAX, 0));
    ARM_MPU_Enable(0);
}

/* Each case body runs with the guards on and returns a failure reason, or NULL. */
typedef const char *(*case_fn)(uint32_t blockSize);

static void run(const char *name, case_fn body, uint32_t blockSize)
{
    const char *volatile reason = NULL;
    ++cases;
    memset(arena, CANARY, sizeof(arena));
    fault_reason = NULL;
    ticks = 0;
    if (setjmp(recover_env) == 0)
    {
        running = 1;
        protect();
        reason = body(blockSize);
        ARM_MPU_Disable();
        running = 0;
    }
    else
        reason = fault_reason;
    ARM_MPU_Disable();
    if (reason)
    {
        ++failures;
        printf("FAIL: %s blockSize=%lu (%s)\n", name, (unsigned long)blockSize, reason);
    }
}

/* The arena after the init, compared after the processing call. */
static void take_snapshot(void)
{
    ARM_MPU_Disable();
    memcpy(snapshot, arena, sizeof(arena));
    protect();
}

static const char *unchanged(void)
{
    ARM_MPU_Disable();
    return memcmp(snapshot, arena, sizeof(arena)) ? "wrote to its buffers" : NULL;
}

#define PROCESS_CASE(NAME, INSTANCE, INIT, CALL)                                                                     \
    static const char *case_##NAME(uint32_t blockSize)                                                               \
    {                                                                                                                \
        INSTANCE S;                                                                                                  \
        INIT;                                                                                                        \
        take_snapshot();                                                                                             \
        CALL;                                                                                                        \
        return unchanged();                                                                                          \
    }

PROCESS_CASE(df1_f32, arm_biquad_casd_df1_inst_f32, arm_biquad_cascade_df1_init_f32(&S, 0U, COEFFS, STATE),
             arm_biquad_cascade_df1_f32(&S, SRC, DST, blockSize))
PROCESS_CASE(df1_q31, arm_biquad_casd_df1_inst_q31, arm_biquad_cascade_df1_init_q31(&S, 0U, COEFFS, STATE, 1),
             arm_biquad_cascade_df1_q31(&S, SRC, DST, blockSize))
PROCESS_CASE(df1_fast_q31, arm_biquad_casd_df1_inst_q31, arm_biquad_cascade_df1_init_q31(&S, 0U, COEFFS, STATE, 1),
             arm_biquad_cascade_df1_fast_q31(&S, SRC, DST, blockSize))
PROCESS_CASE(df1_q15, arm_biquad_casd_df1_inst_q15, arm_biquad_cascade_df1_init_q15(&S, 0U, COEFFS, STATE, 1),
             arm_biquad_cascade_df1_q15(&S, SRC, DST, blockSize))
PROCESS_CASE(df1_fast_q15, arm_biquad_casd_df1_inst_q15, arm_biquad_cascade_df1_init_q15(&S, 0U, COEFFS, STATE, 1),
             arm_biquad_cascade_df1_fast_q15(&S, SRC, DST, blockSize))
PROCESS_CASE(cas_df1_32x64_q31, arm_biquad_cas_df1_32x64_ins_q31,
             arm_biquad_cas_df1_32x64_init_q31(&S, 0U, COEFFS, STATE, 1),
             arm_biquad_cas_df1_32x64_q31(&S, SRC, DST, blockSize))
PROCESS_CASE(df2T_f32, arm_biquad_cascade_df2T_instance_f32, arm_biquad_cascade_df2T_init_f32(&S, 0U, COEFFS, STATE),
             arm_biquad_cascade_df2T_f32(&S, SRC, DST, blockSize))
PROCESS_CASE(df2T_f64, arm_biquad_cascade_df2T_instance_f64, arm_biquad_cascade_df2T_init_f64(&S, 0U, COEFFS, STATE),
             arm_biquad_cascade_df2T_f64(&S, SRC, DST, blockSize))
PROCESS_CASE(stereo_df2T_f32, arm_biquad_cascade_stereo_df2T_instance_f32,
             arm_biquad_cascade_stereo_df2T_init_f32(&S, 0U, COEFFS, STATE),
             arm_biquad_cascade_stereo_df2T_f32(&S, SRC, DST, blockSize))
PROCESS_CASE(fir_f64, arm_fir_instance_f64, arm_fir_init_f64(&S, 0U, COEFFS, STATE, blockSize),
             arm_fir_f64(&S, SRC, DST, blockSize))
PROCESS_CASE(fir_f32, arm_fir_instance_f32, arm_fir_init_f32(&S, 0U, COEFFS, STATE, blockSize),
             arm_fir_f32(&S, SRC, DST, blockSize))
PROCESS_CASE(fir_q31, arm_fir_instance_q31, arm_fir_init_q31(&S, 0U, COEFFS, STATE, blockSize),
             arm_fir_q31(&S, SRC, DST, blockSize))
PROCESS_CASE(fir_fast_q31, arm_fir_instance_q31, arm_fir_init_q31(&S, 0U, COEFFS, STATE, blockSize),
             arm_fir_fast_q31(&S, SRC, DST, blockSize))
PROCESS_CASE(fir_q7, arm_fir_instance_q7, arm_fir_init_q7(&S, 0U, COEFFS, STATE, blockSize),
             arm_fir_q7(&S, SRC, DST, blockSize))
#if defined(ARM_FLOAT16_SUPPORTED)
PROCESS_CASE(df1_f16, arm_biquad_casd_df1_inst_f16, arm_biquad_cascade_df1_init_f16(&S, 0U, COEFFS, STATE),
             arm_biquad_cascade_df1_f16(&S, SRC, DST, blockSize))
PROCESS_CASE(df2T_f16, arm_biquad_cascade_df2T_instance_f16, arm_biquad_cascade_df2T_init_f16(&S, 0U, COEFFS, STATE),
             arm_biquad_cascade_df2T_f16(&S, SRC, DST, blockSize))
PROCESS_CASE(stereo_df2T_f16, arm_biquad_cascade_stereo_df2T_instance_f16,
             arm_biquad_cascade_stereo_df2T_init_f16(&S, 0U, COEFFS, STATE),
             arm_biquad_cascade_stereo_df2T_f16(&S, SRC, DST, blockSize))
PROCESS_CASE(fir_f16, arm_fir_instance_f16, arm_fir_init_f16(&S, 0U, COEFFS, STATE, blockSize),
             arm_fir_f16(&S, SRC, DST, blockSize))
#endif

/* A void FIR init with no tap and a block size of 0 sets the fields and writes nothing. */
#define VOID_INIT_CASE(NAME, INSTANCE, INIT)                                                                         \
    static const char *case_##NAME(uint32_t blockSize)                                                               \
    {                                                                                                                \
        INSTANCE S;                                                                                                  \
        take_snapshot();                                                                                             \
        INIT(&S, 0U, COEFFS, STATE, blockSize);                                                                      \
        if (unchanged())                                                                                             \
            return "wrote to its buffers";                                                                           \
        return S.numTaps == 0U && S.pState == STATE && S.pCoeffs == COEFFS ? NULL : "set the wrong fields";         \
    }

VOID_INIT_CASE(fir_init_f64, arm_fir_instance_f64, arm_fir_init_f64)
VOID_INIT_CASE(fir_init_f32, arm_fir_instance_f32, arm_fir_init_f32)
VOID_INIT_CASE(fir_init_q31, arm_fir_instance_q31, arm_fir_init_q31)
VOID_INIT_CASE(fir_init_q7, arm_fir_instance_q7, arm_fir_init_q7)
#if defined(ARM_FLOAT16_SUPPORTED)
VOID_INIT_CASE(fir_init_f16, arm_fir_instance_f16, arm_fir_init_f16)
#endif

/* An init that returns a status refuses 0 taps and leaves the instance and the buffers alone. */
#define STATUS_INIT_CASE(NAME, INSTANCE, CALL)                                                                       \
    static const char *case_##NAME(uint32_t blockSize)                                                               \
    {                                                                                                                \
        INSTANCE S;                                                                                                  \
        arm_status status;                                                                                           \
        memset(&S, CANARY, sizeof(S));                                                                               \
        memcpy(instance_before, &S, sizeof(S));                                                                      \
        take_snapshot();                                                                                             \
        status = CALL;                                                                                               \
        if (unchanged())                                                                                             \
            return "wrote to its buffers";                                                                           \
        if (memcmp(instance_before, &S, sizeof(S)) != 0)                                                             \
            return "wrote to the instance";                                                                          \
        return status == ARM_MATH_ARGUMENT_ERROR ? NULL : "did not return ARM_MATH_ARGUMENT_ERROR";                  \
    }

STATUS_INIT_CASE(fir_init_q15, arm_fir_instance_q15, arm_fir_init_q15(&S, 0U, COEFFS, STATE, blockSize))
STATUS_INIT_CASE(fir_decimate_init_f64, arm_fir_decimate_instance_f64,
                 arm_fir_decimate_init_f64(&S, 0U, 2U, COEFFS, STATE, blockSize))
STATUS_INIT_CASE(fir_decimate_init_f32, arm_fir_decimate_instance_f32,
                 arm_fir_decimate_init_f32(&S, 0U, 2U, COEFFS, STATE, blockSize))
STATUS_INIT_CASE(fir_decimate_init_q31, arm_fir_decimate_instance_q31,
                 arm_fir_decimate_init_q31(&S, 0U, 2U, COEFFS, STATE, blockSize))
STATUS_INIT_CASE(fir_decimate_init_q15, arm_fir_decimate_instance_q15,
                 arm_fir_decimate_init_q15(&S, 0U, 2U, COEFFS, STATE, blockSize))
STATUS_INIT_CASE(fir_interpolate_init_f32, arm_fir_interpolate_instance_f32,
                 arm_fir_interpolate_init_f32(&S, 2U, 0U, COEFFS, STATE, blockSize))
STATUS_INIT_CASE(fir_interpolate_init_q31, arm_fir_interpolate_instance_q31,
                 arm_fir_interpolate_init_q31(&S, 2U, 0U, COEFFS, STATE, blockSize))
STATUS_INIT_CASE(fir_interpolate_init_q15, arm_fir_interpolate_instance_q15,
                 arm_fir_interpolate_init_q15(&S, 2U, 0U, COEFFS, STATE, blockSize))

#define RUN_PROCESS(NAME)                                                                                            \
    do                                                                                                               \
    {                                                                                                                \
        run(#NAME, case_##NAME, 4U);                                                                                 \
        run(#NAME, case_##NAME, 17U);                                                                                \
    } while (0)

int main(void)
{
    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk | SCB_SHCSR_BUSFAULTENA_Msk | SCB_SHCSR_USGFAULTENA_Msk;
    SysTick->LOAD = 0xFFFFFFU;
    SysTick->VAL = 0U;
    SysTick->CTRL = SysTick_CTRL_CLKSOURCE_Msk | SysTick_CTRL_TICKINT_Msk | SysTick_CTRL_ENABLE_Msk;
    RUN_PROCESS(df1_f32);
    RUN_PROCESS(df1_q31);
    RUN_PROCESS(df1_fast_q31);
    RUN_PROCESS(df1_q15);
    RUN_PROCESS(df1_fast_q15);
    RUN_PROCESS(cas_df1_32x64_q31);
    RUN_PROCESS(df2T_f32);
    RUN_PROCESS(df2T_f64);
    RUN_PROCESS(stereo_df2T_f32);
    RUN_PROCESS(fir_f64);
    RUN_PROCESS(fir_f32);
    RUN_PROCESS(fir_q31);
    RUN_PROCESS(fir_fast_q31);
    RUN_PROCESS(fir_q7);
#if defined(ARM_FLOAT16_SUPPORTED)
    RUN_PROCESS(df1_f16);
    RUN_PROCESS(df2T_f16);
    RUN_PROCESS(stereo_df2T_f16);
    RUN_PROCESS(fir_f16);
#endif
    run("fir_init_f64", case_fir_init_f64, 0U);
    run("fir_init_f32", case_fir_init_f32, 0U);
    run("fir_init_q31", case_fir_init_q31, 0U);
    run("fir_init_q7", case_fir_init_q7, 0U);
#if defined(ARM_FLOAT16_SUPPORTED)
    run("fir_init_f16", case_fir_init_f16, 0U);
#endif
    run("fir_init_q15", case_fir_init_q15, 4U);
    run("fir_decimate_init_f64", case_fir_decimate_init_f64, 4U);
    run("fir_decimate_init_f32", case_fir_decimate_init_f32, 4U);
    run("fir_decimate_init_q31", case_fir_decimate_init_q31, 4U);
    run("fir_decimate_init_q15", case_fir_decimate_init_q15, 4U);
    run("fir_interpolate_init_f32", case_fir_interpolate_init_f32, 4U);
    run("fir_interpolate_init_q31", case_fir_interpolate_init_q31, 4U);
    run("fir_interpolate_init_q15", case_fir_interpolate_init_q15, 4U);
    SysTick->CTRL = 0U;
    if (failures == 0U)
        printf("PASS: %u zero-length filter cases (%s)\n", cases, ZERO_IMAGE);
    else
        printf("FAIL: %u zero-length filter cases (%s)\n", failures, ZERO_IMAGE);
    return failures != 0U;
}
