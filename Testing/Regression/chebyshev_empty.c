/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: arm_chebyshev_distance_f32, _f16 and _f64 read nothing past pA and pB and return 0 for
 * blockSize 0. Each of the two buffers in turn ends at an MPU guard, for blockSize 0 to 9 and 15 to 17; a fault
 * in the guard is recovered and reported. The inputs are multiples of 1/256 in [-4, 4], so every difference is
 * exact in each type and the result, the largest |a - b|, is compared bit for bit.
 */
#include "ARMCM55.h"
#include "dsp/distance_functions.h"
#include "dsp/distance_functions_f16.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "regression_checks.h"

#if !defined(ARM_FLOAT16_SUPPORTED)
#error This regression requires float16 support.
#endif

#define MAX_N 17U
#define BUFFER_BYTES 160U /* 17 float64, rounded up to the MPU granule */
#define GUARD_BYTES REGRESSION_GUARD_BYTES(8U)

extern void regression_console_init(void);

enum { PA, PB, BUFFERS };
static const char *const names[BUFFERS] = {"pA", "pB"};
static const unsigned sizes[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17};

static unsigned char arena[BUFFER_BYTES + GUARD_BYTES] __ALIGNED(32);
#define GUARD ((uintptr_t)arena + BUFFER_BYTES)

static jmp_buf recover_env;
static volatile unsigned faulted;
static unsigned cases, failures;
static uint32_t seed = 12345U;

static int next_value(void)
{
    seed = seed * 1664525U + 1013904223U;
    return (int)((seed >> 8) % 2049U) - 1024;
}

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

void HardFault_Handler(void)
{
    ARM_MPU_Disable();
    printf("FAIL: HardFault, CFSR 0x%08lx, HFSR 0x%08lx\n", (unsigned long)SCB->CFSR, (unsigned long)SCB->HFSR);
    exit(1);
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

static void report(const char *type, unsigned n, unsigned guarded, uint64_t got, uint64_t want, int digits)
{
    ++cases;
    if (faulted)
    {
        ++failures;
        printf("FAIL: %s blockSize=%u %s read past its end\n", type, n, names[guarded]);
    }
    else if (got != want)
    {
        ++failures;
        printf("FAIL: %s blockSize=%u %s returned 0x%0*llx expected 0x%0*llx\n", type, n, names[guarded], digits,
               (unsigned long long)got, digits, (unsigned long long)want);
    }
}

#define DEFINE_RUN(TYPE, FLOAT, WORD, DIGITS)                                                         \
    static void run_##TYPE(unsigned n, unsigned guarded)                                             \
    {                                                                                                \
        static FLOAT plain[BUFFERS][MAX_N];                                                          \
        static volatile FLOAT result;                                                                \
        FLOAT *p[BUFFERS] = {plain[PA], plain[PB]};                                                  \
        float64_t want = 0.0;                                                                        \
        p[guarded] = (FLOAT *)GUARD - n;                                                             \
        for (unsigned i = 0; i < n; ++i)                                                             \
        {                                                                                            \
            const float64_t a = next_value() / 256.0, b = next_value() / 256.0;                      \
            p[PA][i] = (FLOAT)a;                                                                     \
            p[PB][i] = (FLOAT)b;                                                                     \
            if (fabs(a - b) > want)                                                                  \
                want = fabs(a - b);                                                                  \
        }                                                                                            \
        const FLOAT expected = (FLOAT)want;                                                          \
        result = (FLOAT)-1.0;                                                                        \
        faulted = 0;                                                                                 \
        if (setjmp(recover_env) == 0)                                                                \
        {                                                                                            \
            protect_guard();                                                                         \
            result = arm_chebyshev_distance_##TYPE(p[PA], p[PB], n);                                 \
        }                                                                                            \
        ARM_MPU_Disable();                                                                           \
        const FLOAT got = result;                                                                    \
        WORD got_bits, want_bits;                                                                    \
        memcpy(&got_bits, &got, sizeof(got_bits));                                                   \
        memcpy(&want_bits, &expected, sizeof(want_bits));                                            \
        report(#TYPE, n, guarded, got_bits, want_bits, DIGITS);                                      \
    }

DEFINE_RUN(f32, float32_t, uint32_t, 8)
DEFINE_RUN(f16, float16_t, uint16_t, 4)
DEFINE_RUN(f64, float64_t, uint64_t, 16)

int main(void)
{
    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    for (unsigned guarded = 0; guarded < BUFFERS; ++guarded)
        for (unsigned k = 0; k < sizeof(sizes) / sizeof(sizes[0]); ++k)
        {
            run_f32(sizes[k], guarded);
            run_f16(sizes[k], guarded);
            run_f64(sizes[k], guarded);
        }
    if (failures == 0)
        printf("PASS: %u Chebyshev distance cases\n", cases);
    return failures != 0;
}
