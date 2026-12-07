/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 *
 * CFFT F16 alignment regression for Corstone-300 (Cortex-M55, Helium).
 *
 * arm_cfft_f16 documents no alignment requirement beyond the float16
 * element: a buffer at 2 mod 4 is a valid argument. The Helium kernel loaded
 * and stored the complex pairs of its last radix-4 stage with 32-bit gathers
 * and scatters, which take an UNALIGNED UsageFault on such a buffer. Each
 * (length, direction, bitReverseFlag) configuration therefore runs twice, on
 * a word-aligned buffer and on the same data at offset 2, and the two outputs
 * must be bit-identical. The natural-order outputs are also checked against
 * a double-precision FFT, and an FNV-1a hash of each aligned output is
 * printed so that runs of different kernels or compilers can be compared for
 * bit-identity.
 *
 * The buffer ends at an MPU-inaccessible guard (canary bytes fill the rest
 * of the slot). An UNALIGNED UsageFault or a guard hit inside a call (the
 * upstream kernel also reads past the end of an aligned buffer, a defect
 * this fork fixed before) is recovered by rewriting the stacked return
 * address and counted, so a faulting kernel reports every faulting call
 * (with UFSR or MMFAR and the faulting PC) instead of dying on the first
 * one. A guard hit outside a call still ends the run.
 */
#include "ARMCM55.h"
#include "dsp/transform_functions_f16.h"
#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#if !defined(ARM_MATH_MVE_FLOAT16) || defined(ARM_MATH_AUTOVECTORIZE)
#error This regression requires the handwritten MVE float16 kernels.
#endif

#define MAX_LEN 4096U
#define BUF_BYTES (4U * MAX_LEN)
#define GUARD_BYTES REGRESSION_GUARD_BYTES(BUF_BYTES)
#define SLOT_BYTES (BUF_BYTES + 32U)
#define HI_GUARD (GUARD_BYTES + SLOT_BYTES)
#define CANARY 0x5AU
/* Float16 rounding over up to 6 radix-4 stages, relative to the largest
 * reference magnitude; the worst case measured on the FVP is documented in
 * Testing/Regression/README.md. */
#define TOL_REL (1.0 / 64.0)
#define FPSCR_LTPSIZE_MASK (7UL << 16)
#define FPSCR_LTPSIZE_NONE (4UL << 16)

_Static_assert(GUARD_BYTES % 32U == 0U && SLOT_BYTES % 32U == 0U,
               "the guards must start on an MPU granule");

extern void regression_console_init(void);

/* [guard | canary-filled slot, buffer ends at the next guard | guard] */
static uint8_t arena[HI_GUARD + GUARD_BYTES] __ALIGNED(32);
static float16_t input[2U * MAX_LEN];
static float16_t aligned_out[2U * MAX_LEN];
static double ref_re[MAX_LEN], ref_im[MAX_LEN];

static jmp_buf recover_env;
static volatile uint32_t armed, mem_probe, fault_pc, fault_ufsr, fault_mmfar, fault_guard;

static void recover(void)
{
    /* The abandoned instruction may belong to a tail-predicated loop. */
    __set_FPSCR((__get_FPSCR() & ~FPSCR_LTPSIZE_MASK) | FPSCR_LTPSIZE_NONE);
    longjmp(recover_env, 1);
}

/* Rewrite the stacked PC so that the exception returns into recover(), which
 * unwinds to the current call. ICI/IT and ECI bits in the stacked xPSR are
 * cleared because the interrupted instruction is abandoned. */
void usagefault_c(uint32_t *frame)
{
    const uint32_t cfsr = SCB->CFSR;
    SCB->CFSR = cfsr;
    if (!armed || !(cfsr & SCB_CFSR_UNALIGNED_Msk))
    {
        ARM_MPU_Disable();
        printf("FAIL: unexpected UsageFault, CFSR 0x%08lx, PC 0x%08lx\n",
               (unsigned long)cfsr, (unsigned long)frame[6]);
        exit(1);
    }
    armed = 0;
    fault_guard = 0;
    fault_ufsr = cfsr >> 16;
    fault_pc = frame[6];
    frame[6] = (uint32_t)recover & ~1U;
    frame[7] &= ~0x0600FC00U;
    frame[7] |= 1U << 24; /* Thumb state */
}

__attribute__((naked)) void UsageFault_Handler(void)
{
    __asm volatile(
        "tst lr, #4\n"
        "ite eq\n"
        "mrseq r0, msp\n"
        "mrsne r0, psp\n"
        "b usagefault_c\n");
}

/* A guard hit by an armed call is the upstream kernel reading past the end
 * of an aligned buffer: recover and count it like the UsageFault, so the
 * control reports every faulting call. The handler also recovers for the
 * guard self-test's probe reads; any other guard hit ends the run. */
void memmanage_c(uint32_t *frame)
{
    const uint32_t cfsr = SCB->CFSR;
    ARM_MPU_Disable();
    SCB->CFSR = cfsr;
    if (!mem_probe && !armed)
    {
        printf("FAIL: the kernel touched a guard (MMFAR 0x%08lx, arena 0x%08lx)\n",
               (unsigned long)SCB->MMFAR, (unsigned long)(uintptr_t)arena);
        exit(1);
    }
    if (armed)
    {
        armed = 0;
        fault_guard = 1;
        fault_mmfar = (cfsr & SCB_CFSR_MMARVALID_Msk) ? SCB->MMFAR : 0U;
        fault_pc = frame[6];
    }
    mem_probe = 0;
    frame[6] = (uint32_t)recover & ~1U;
    frame[7] &= ~0x0600FC00U;
    frame[7] |= 1U << 24; /* Thumb state */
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

/* Any other fault ends the run: the model would spin in the default handler
 * until the runner's timeout. */
void HardFault_Handler(void)
{
    ARM_MPU_Disable();
    printf("FAIL: HardFault, CFSR 0x%08lx, HFSR 0x%08lx\n",
           (unsigned long)SCB->CFSR, (unsigned long)SCB->HFSR);
    exit(1);
}

/* Unmap both guards; everything else stays accessible. No background map. */
static void protect_guards(void)
{
    const uintptr_t a = (uintptr_t)arena;
    const uintptr_t span[3][2] = {
        {0U, a},
        {a + GUARD_BYTES, a + HI_GUARD},
        {a + HI_GUARD + GUARD_BYTES, 0U},
    };
    ARM_MPU_Disable();
    for (uint32_t region = 0; region < ((MPU->TYPE >> 8) & 0xffU); ++region)
    {
        ARM_MPU_ClrRegion(region);
    }
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    for (uint32_t region = 0; region < 3U; ++region)
    {
        ARM_MPU_SetRegion(region, ARM_MPU_RBAR(span[region][0], ARM_MPU_SH_NON, 0, 1, 0),
                          ARM_MPU_RLAR(span[region][1] - 1U, 0));
    }
    ARM_MPU_Enable(0);
}

/* A read of the first and of the last word of each guard must fault;
 * otherwise no case below proves anything. */
static int guards_work(void)
{
    static const uint32_t probe[] = {0U, GUARD_BYTES - 4U, HI_GUARD, HI_GUARD + GUARD_BYTES - 4U};
    if (((MPU->TYPE >> 8) & 0xffU) < 3U)
    {
        printf("FAIL: the MPU has fewer than 3 regions\n");
        return 0;
    }
    for (unsigned i = 0; i < sizeof(probe) / sizeof(probe[0]); ++i)
    {
        volatile const uint32_t *p = (const uint32_t *)(arena + probe[i]);
        volatile int faulted = 1;
        if (setjmp(recover_env) == 0)
        {
            mem_probe = 1;
            protect_guards();
            (void)*p;
            faulted = 0;
        }
        mem_probe = 0;
        ARM_MPU_Disable();
        if (!faulted)
        {
            printf("FAIL: a read of the guard at %p did not fault\n", (void *)p);
            return 0;
        }
    }
    return 1;
}

static uint32_t fnv1a(const uint8_t *data, uint32_t bytes)
{
    uint32_t hash = 2166136261U;
    for (uint32_t i = 0; i < bytes; ++i)
    {
        hash = (hash ^ data[i]) * 16777619U;
    }
    return hash;
}

/* In-place iterative double FFT (a DFT over 4096 points would be too slow on
 * the model). The F16 CFFT divides by len in the inverse direction only; the
 * inverse uses +j, the forward -j. */
static void reference_fft(uint32_t len, unsigned inverse)
{
    for (uint32_t i = 0, j = 0; i < len; ++i)
    {
        if (i < j)
        {
            double t = ref_re[i]; ref_re[i] = ref_re[j]; ref_re[j] = t;
            t = ref_im[i]; ref_im[i] = ref_im[j]; ref_im[j] = t;
        }
        uint32_t bit = len >> 1;
        for (; j & bit; bit >>= 1)
        {
            j ^= bit;
        }
        j |= bit;
    }
    for (uint32_t m = 2; m <= len; m <<= 1)
    {
        const double ang = (inverse ? 2.0 : -2.0) * M_PI / (double)m;
        for (uint32_t k = 0; k < len; k += m)
        {
            for (uint32_t j = 0; j < m / 2U; ++j)
            {
                const double c = cos(ang * (double)j), s = sin(ang * (double)j);
                const uint32_t lo = k + j, hi = lo + m / 2U;
                const double tr = ref_re[hi] * c - ref_im[hi] * s;
                const double ti = ref_re[hi] * s + ref_im[hi] * c;
                ref_re[hi] = ref_re[lo] - tr;
                ref_im[hi] = ref_im[lo] - ti;
                ref_re[lo] += tr;
                ref_im[lo] += ti;
            }
        }
    }
    if (inverse)
    {
        for (uint32_t i = 0; i < len; ++i)
        {
            ref_re[i] /= (double)len;
            ref_im[i] /= (double)len;
        }
    }
}

/* One arm_cfft_f16 call on the buffer ending at the upper guard, at the given
 * byte offset below its word-aligned position. Returns 0 on success, 1 on a
 * recovered UNALIGNED UsageFault. */
static int run_call(const arm_cfft_instance_f16 *S, uint32_t len, unsigned inverse,
                    unsigned brev, unsigned offset)
{
    uint8_t *const slot = arena + GUARD_BYTES;
    float16_t *const buf = (float16_t *)(arena + HI_GUARD - 4U * len - offset);

    memset(slot, CANARY, SLOT_BYTES);
    memcpy(buf, input, 4U * len);
    if (setjmp(recover_env) != 0)
    {
        armed = 0;
        ARM_MPU_Disable();
        if (fault_guard)
        {
            printf("FAULT: CFFT F16 %s len %u brev %u offset %u guard MMFAR 0x%08lx PC 0x%08lx\n",
                   inverse ? "inverse" : "forward", (unsigned)len, brev, offset,
                   (unsigned long)fault_mmfar, (unsigned long)fault_pc);
        }
        else
        {
            printf("FAULT: CFFT F16 %s len %u brev %u offset %u UFSR 0x%04lx PC 0x%08lx\n",
                   inverse ? "inverse" : "forward", (unsigned)len, brev, offset,
                   (unsigned long)fault_ufsr, (unsigned long)fault_pc);
        }
        return 1;
    }
    armed = 1;
    protect_guards();
    arm_cfft_f16(S, buf, (uint8_t)inverse, (uint8_t)brev);
    armed = 0;
    ARM_MPU_Disable();
    for (uint32_t i = 0; i < SLOT_BYTES; ++i)
    {
        if ((slot + i < (uint8_t *)buf || slot + i >= (uint8_t *)buf + 4U * len)
            && slot[i] != CANARY)
        {
            printf("FAIL: CFFT F16 %s len %u brev %u offset %u changed a canary at slot+%u\n",
                   inverse ? "inverse" : "forward", (unsigned)len, brev, offset, (unsigned)i);
            exit(1);
        }
    }
    if (offset == 0U)
    {
        memcpy(aligned_out, buf, 4U * len);
    }
    else if (memcmp(aligned_out, buf, 4U * len) != 0)
    {
        const uint16_t *got = (const uint16_t *)buf, *want = (const uint16_t *)aligned_out;
        uint32_t first = 0;
        while (want[first] == got[first])
        {
            ++first;
        }
        printf("FAIL: CFFT F16 %s len %u brev %u: unaligned output differs at element %u (0x%04x != 0x%04x)\n",
               inverse ? "inverse" : "forward", (unsigned)len, brev, (unsigned)first,
               (unsigned)got[first], (unsigned)want[first]);
        exit(1);
    }
    return 0;
}

/* Aligned then unaligned call on one instance; the aligned output feeds the
 * hash and, in natural order, the double-precision reference. */
static int run_config(const arm_cfft_instance_f16 *S, uint32_t len, unsigned inverse,
                      unsigned brev, unsigned *calls, unsigned *faults)
{
    int aligned_faulted;

    for (uint32_t i = 0; i < 2U * len; ++i)
    {
        /* Values in [-0.5, 0.5): the forward sums stay far below the float16 range. */
        input[i] = (float16_t)((double)(int32_t)((((i * 2654435761U) >> 13) & 0x3fffU) - 0x2000) / 16384.0);
    }
    aligned_faulted = run_call(S, len, inverse, brev, 0U);
    *calls += 1U;
    *faults += (unsigned)aligned_faulted;
    *faults += (unsigned)run_call(S, len, inverse, brev, 2U);
    *calls += 1U;
    if (aligned_faulted)
    {
        return 0;
    }
    printf("CASE: len %4u %s brev %u hash 0x%08lx\n", (unsigned)len,
           inverse ? "inverse" : "forward", brev,
           (unsigned long)fnv1a((const uint8_t *)aligned_out, 4U * len));
    if (brev)
    {
        double worst = 0.0, peak = 0.0;
        for (uint32_t i = 0; i < len; ++i)
        {
            ref_re[i] = (double)input[2U * i];
            ref_im[i] = (double)input[2U * i + 1U];
        }
        reference_fft(len, inverse);
        for (uint32_t i = 0; i < len; ++i)
        {
            if (fabs(ref_re[i]) > peak) peak = fabs(ref_re[i]);
            if (fabs(ref_im[i]) > peak) peak = fabs(ref_im[i]);
        }
        for (uint32_t i = 0; i < len; ++i)
        {
            if (regression_nonfinite_f16(&aligned_out[2U * i]) || regression_nonfinite_f16(&aligned_out[2U * i + 1U]))
            {
                printf("FAIL: CFFT F16 %s len %u bin %u is not finite\n",
                       inverse ? "inverse" : "forward", (unsigned)len, (unsigned)i);
                return 1;
            }
            const double er = fabs((double)aligned_out[2U * i] - ref_re[i]);
            const double ei = fabs((double)aligned_out[2U * i + 1U] - ref_im[i]);
            if (er > worst) worst = er;
            if (ei > worst) worst = ei;
        }
        worst /= peak;
        printf("REF: len %4u %s max error %.2e of the peak\n", (unsigned)len,
               inverse ? "inverse" : "forward", worst);
        if (!(worst <= TOL_REL))
        {
            printf("FAIL: CFFT F16 %s len %u is off the reference by %.2e of the peak\n",
                   inverse ? "inverse" : "forward", (unsigned)len, worst);
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    static const uint32_t lengths[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    arm_cfft_instance_f16 S;
    unsigned calls = 0, faults = 0;

    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk | SCB_SHCSR_USGFAULTENA_Msk;
    __DSB();
    __ISB();
    if (!guards_work())
    {
        return 1;
    }
    for (unsigned i = 0; i < sizeof(lengths) / sizeof(lengths[0]); ++i)
    {
        if (arm_cfft_init_f16(&S, (uint16_t)lengths[i]) != ARM_MATH_SUCCESS)
        {
            printf("FAIL: init length %u\n", (unsigned)lengths[i]);
            return 1;
        }
        for (unsigned inverse = 0; inverse < 2U; ++inverse)
        {
            for (unsigned brev = 0; brev < 2U; ++brev)
            {
                if (run_config(&S, lengths[i], inverse, brev, &calls, &faults))
                {
                    return 1;
                }
            }
        }
    }
    if (faults != 0)
    {
        printf("FAIL: %u of %u CFFT F16 calls faulted (helium)\n", faults, calls);
        return 1;
    }
    printf("PASS: %u CFFT F16 alignment calls (helium)\n", calls);
    return 0;
}
