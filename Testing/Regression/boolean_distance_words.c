/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the boolean distances read (numberOfBools + 31) / 32 words of pA and pB and none past
 * them. Each of the two buffers in turn ends at an MPU guard, for numberOfBools around the 32-bit words and the
 * 128-bit Helium blocks, 0 included; a fault in the guard is recovered and reported. The four counts of
 * arm_boolean_distance_TT_FF_TF_FT are compared with a model of the documented packing (a partial last word holds
 * its booleans in its most significant bits), and each distance, bit for bit, with the same call on copies padded
 * with a word of ones.
 */
#include "ARMCM55.h"
#include "dsp/distance_functions.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#define MAX_WORDS 10U
#define BUFFER_BYTES 64U /* 10 words, rounded up to the MPU granule */
#define GUARD_BYTES REGRESSION_GUARD_BYTES(4U)

extern void regression_console_init(void);
extern void arm_boolean_distance_TT_FF_TF_FT(const uint32_t *pA, const uint32_t *pB, uint32_t numberOfBools,
                                             uint32_t *cTT, uint32_t *cFF, uint32_t *cTF, uint32_t *cFT);

enum { PA, PB, BUFFERS };
static const char *const names[BUFFERS] = {"pA", "pB"};
static const unsigned sizes[] = {0, 1, 31, 32, 33, 63, 64, 96, 127, 128, 129, 160, 255, 256, 257, 300};

typedef float32_t (*distance_fn)(const uint32_t *, const uint32_t *, uint32_t);
static const struct
{
    const char *name;
    distance_fn fn;
} distances[] = {
    {"dice", arm_dice_distance},
    {"hamming", arm_hamming_distance},
    {"jaccard", arm_jaccard_distance},
    {"kulsinski", arm_kulsinski_distance},
    {"rogerstanimoto", arm_rogerstanimoto_distance},
    {"russellrao", arm_russellrao_distance},
    {"sokalmichener", arm_sokalmichener_distance},
    {"sokalsneath", arm_sokalsneath_distance},
    {"yule", arm_yule_distance},
};
#define DISTANCES (sizeof(distances) / sizeof(distances[0]))

static unsigned char arena[BUFFER_BYTES + GUARD_BYTES] __ALIGNED(32);
#define GUARD ((uintptr_t)arena + BUFFER_BYTES)

static jmp_buf recover_env;
static volatile unsigned faulted;
static unsigned cases, failures;
static uint32_t seed = 12345U;

static uint32_t next_word(void)
{
    seed = seed * 1664525U + 1013904223U;
    const uint32_t high = seed >> 16;
    seed = seed * 1664525U + 1013904223U;
    return (high << 16) | (seed >> 16);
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

/* Boolean i of a packed vector of n booleans. */
static unsigned boolean(const uint32_t *p, unsigned n, unsigned i)
{
    const unsigned word = i / 32U, rest = n % 32U;
    const unsigned bit = word < n / 32U ? i % 32U : 32U - rest + i % 32U;
    return (p[word] >> bit) & 1U;
}

static void fail(unsigned n, unsigned guarded, const char *what, const char *why)
{
    ++failures;
    printf("FAIL: %s numberOfBools=%u %s %s\n", what, n, names[guarded], why);
}

static void run(unsigned n, unsigned guarded)
{
    static uint32_t plain[BUFFERS][MAX_WORDS], padded[BUFFERS][MAX_WORDS + 1U];
    const unsigned words = (n + 31U) / 32U;
    uint32_t *p[BUFFERS] = {plain[PA], plain[PB]};
    p[guarded] = (uint32_t *)GUARD - words;
    for (unsigned b = 0; b < BUFFERS; ++b)
    {
        for (unsigned w = 0; w < words; ++w)
            p[b][w] = padded[b][w] = next_word();
        padded[b][words] = UINT32_MAX;
    }

    uint32_t want[4] = {0U, 0U, 0U, 0U};
    for (unsigned i = 0; i < n; ++i)
    {
        const unsigned a = boolean(p[PA], n, i), b = boolean(p[PB], n, i);
        ++want[a ? (b ? 0 : 2) : (b ? 3 : 1)];
    }
    static volatile uint32_t got[4];
    for (unsigned k = 0; k < 4U; ++k)
        got[k] = UINT32_MAX;
    faulted = 0;
    if (setjmp(recover_env) == 0)
    {
        protect_guard();
        arm_boolean_distance_TT_FF_TF_FT(p[PA], p[PB], n, (uint32_t *)&got[0], (uint32_t *)&got[1],
                                         (uint32_t *)&got[2], (uint32_t *)&got[3]);
    }
    ARM_MPU_Disable();
    ++cases;
    if (faulted)
        fail(n, guarded, "counts", "read past its end");
    else if (got[0] != want[0] || got[1] != want[1] || got[2] != want[2] || got[3] != want[3])
        fail(n, guarded, "counts", "differ from the model");

    for (unsigned d = 0; d < DISTANCES; ++d)
    {
        static volatile float32_t result;
        const float32_t reference = distances[d].fn(padded[PA], padded[PB], n);
        result = -1.0f;
        faulted = 0;
        if (setjmp(recover_env) == 0)
        {
            protect_guard();
            result = distances[d].fn(p[PA], p[PB], n);
        }
        ARM_MPU_Disable();
        ++cases;
        const float32_t value = result;
        if (faulted)
            fail(n, guarded, distances[d].name, "read past its end");
        else if (memcmp(&value, &reference, sizeof(value)) != 0)
            fail(n, guarded, distances[d].name, "differs from the padded call");
    }
}

int main(void)
{
    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    for (unsigned guarded = 0; guarded < BUFFERS; ++guarded)
        for (unsigned k = 0; k < sizeof(sizes) / sizeof(sizes[0]); ++k)
            run(sizes[k], guarded);
    if (failures == 0)
        printf("PASS: %u boolean distance cases\n", cases);
    return failures != 0;
}
