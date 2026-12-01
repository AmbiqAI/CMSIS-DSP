/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: arm_fir_q31 stays inside its documented buffers.
 *
 * The state buffer has exactly the documented length, which for Helium is
 * numTaps + blockSize - 1 samples after 8 * ceil(blockSize / 4) words of
 * temporary data, and ends at an MPU-inaccessible guard. The input block of
 * each call ends at a second guard and the coefficients, padded to a multiple
 * of four for Helium, end at a third. Words before the state and around the
 * output are canaries. Each case initializes an instance and makes two calls
 * with the blockSize given at init; the outputs must equal the values
 * run_mve_fir_q31_state_bound.py computed in Python integers, and after each
 * call the state must hold the last numTaps - 1 input samples.
 *
 * A MemManage fault is recovered by rewriting the stacked return address.
 * The case then runs again with one more word between the faulting buffer
 * and its guard, until nothing faults, so one run measures for every case how
 * many words past the state and past the input are touched; the added state
 * words are canaries, which shows whether they were written.
 */
#include "ARMCM55.h"
#include "dsp/filtering_functions.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
#define HELIUM_LAYOUT 1
#else
#define HELIUM_LAYOUT 0
#endif
#if HELIUM_LAYOUT != FIRQ31_EXPECT_HELIUM
#error The image does not select the arm_fir_q31 path the runner asked for.
#endif

typedef struct {
    uint8_t kernel; /* always 0: the table layout is that of mve_q31_filter_exact.c */
    uint16_t a;     /* numTaps */
    uint8_t b;
    uint32_t n;     /* blockSize of each call */
    uint32_t x, c;  /* offsets in Q31F_X and Q31F_C */
    uint32_t e, len;
} q31f_case_t;

#include "fir_q31_state_cases.h"

extern void regression_console_init(void);

#define MAX_TAPS 40U
#define MAX_BLOCK 35U
#define MAX_EXTRA 8U
#define PRE 8U
#define OUT_GUARD 8U
#define SLOT_WORDS 192U /* a multiple of the 32-byte MPU granule */
#define GUARD_BYTES REGRESSION_GUARD_BYTES(SLOT_WORDS * sizeof(q31_t))
#define STATE_CANARY ((q31_t)0x5A5A5A5A)
#define INPUT_PAD ((q31_t)0x1BADB002)
#define OUT_CANARY ((q31_t)0x0DDC0FFE)
#define RANGES 9U
#define CALLS 2U
#define FPSCR_LTPSIZE_MASK (7UL << 16)
#define FPSCR_LTPSIZE_NONE (4UL << 16)

_Static_assert(PRE + 2U * ((MAX_BLOCK + 3U) & ~3U) + MAX_TAPS + MAX_BLOCK - 1U + MAX_EXTRA <= SLOT_WORDS,
               "the largest state does not fit its slot");
_Static_assert((SLOT_WORDS * sizeof(q31_t)) % 32U == 0U, "the guards must start on an MPU granule");

enum { SLOT_STATE, SLOT_INPUT, SLOT_COEF, SLOTS };
enum { RUN_OK, RUN_STATE, RUN_INPUT, RUN_COEF, RUN_OTHER };

typedef struct {
    unsigned state_extra, state_written, input_extra, documented;
    int outside;              /* a canary before the state or around the output changed, or an input changed */
    int wrong;                /* 0, 1 output, 2 state, 3 initializer */
    unsigned call, index;
    long got, want;
} result_t;

static q31_t arena[SLOTS][SLOT_WORDS + GUARD_BYTES / sizeof(q31_t)] __ALIGNED(32);
static q31_t out[OUT_GUARD + CALLS * MAX_BLOCK + OUT_GUARD];
static jmp_buf recover_env;
static volatile uint32_t fault_addr, fault_addr_valid, armed;

static q31_t *slot_end(unsigned slot)
{
    return &arena[slot][SLOT_WORDS];
}

static void recover(void)
{
    /* The abandoned instruction may belong to a tail-predicated loop. */
    __set_FPSCR((__get_FPSCR() & ~FPSCR_LTPSIZE_MASK) | FPSCR_LTPSIZE_NONE);
    longjmp(recover_env, 1);
}

/* Rewrite the stacked PC so that the exception returns into recover(), which
 * unwinds to the current case. ICI/IT and ECI bits in the stacked xPSR are
 * cleared because the interrupted instruction is abandoned. */
void memmanage_c(uint32_t *frame)
{
    const uint32_t cfsr = SCB->CFSR;
    ARM_MPU_Disable();
    fault_addr = SCB->MMFAR;
    fault_addr_valid = (cfsr & SCB_CFSR_MMARVALID_Msk) != 0U;
    SCB->CFSR = cfsr;
    if (!armed)
    {
        printf("FAIL: MemManage fault outside a case, address 0x%08lx\n", (unsigned long)fault_addr);
        exit(1);
    }
    armed = 0;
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

/* Map everything except the three guards. No background map. */
static void protect(void)
{
    uintptr_t base = 0;
    ARM_MPU_Disable();
    for (uint32_t region = 0; region < ((MPU->TYPE >> 8) & 0xffU); ++region)
    {
        ARM_MPU_ClrRegion(region);
    }
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    for (unsigned slot = 0; slot < SLOTS; ++slot)
    {
        const uintptr_t guard = (uintptr_t)slot_end(slot);
        ARM_MPU_SetRegion(slot, ARM_MPU_RBAR(base, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(guard - 1U, 0));
        base = guard + GUARD_BYTES;
    }
    ARM_MPU_SetRegion(SLOTS, ARM_MPU_RBAR(base, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(UINT32_MAX, 0));
    ARM_MPU_Enable(0);
}

/* The slot whose guard holds the last fault address, or SLOTS. A vector
 * access that straddles the start of a guard may be reported at its first
 * byte, up to three words below the guard. */
static unsigned faulting_slot(void)
{
    if (fault_addr_valid)
    {
        for (unsigned slot = 0; slot < SLOTS; ++slot)
        {
            const uintptr_t first = (uintptr_t)slot_end(slot) - 3U * sizeof(q31_t);
            if (fault_addr >= first && fault_addr - first < GUARD_BYTES + 3U * sizeof(q31_t))
                return slot;
        }
    }
    return SLOTS;
}

/* A read of the first and of the last word of each guard must fault and be
 * attributed to that guard; otherwise no case below proves anything. */
static int guards_work(void)
{
    if (((MPU->TYPE >> 8) & 0xffU) < SLOTS + 1U)
    {
        printf("FAIL: the MPU has fewer than %u regions\n", SLOTS + 1U);
        return 0;
    }
    for (unsigned slot = 0; slot < SLOTS; ++slot)
    {
        for (unsigned far = 0; far < 2U; ++far)
        {
            volatile const q31_t *p = slot_end(slot) + (far ? GUARD_BYTES / sizeof(q31_t) - 1U : 0U);
            volatile int faulted = 1;
            if (setjmp(recover_env) == 0)
            {
                armed = 1;
                protect();
                (void)*p;
                faulted = 0;
            }
            armed = 0;
            ARM_MPU_Disable();
            if (!faulted || faulting_slot() != slot)
            {
                printf("FAIL: a read of guard %u at %p is not reported as its fault\n", slot, (void *)p);
                return 0;
            }
        }
    }
    return 1;
}

static int case_valid(const q31f_case_t *t)
{
    return t->kernel == 0U && t->a >= 1U && t->a <= MAX_TAPS && t->n <= MAX_BLOCK && t->len == CALLS * t->n
        && t->x + CALLS * t->n <= sizeof(Q31F_X) / sizeof(Q31F_X[0])
        && t->c + t->a <= sizeof(Q31F_C) / sizeof(Q31F_C[0])
        && t->e + t->len <= sizeof(Q31F_EXPECTED) / sizeof(Q31F_EXPECTED[0]);
}

/* One initialization and CALLS calls, with state_extra and input_extra
 * words between the documented buffers and their guards. */
static int run_once(const q31f_case_t *t, unsigned state_extra, unsigned input_extra, result_t *r)
{
    const unsigned taps = t->a, n = t->n;
    const unsigned temp = HELIUM_LAYOUT ? 2U * ((n + 3U) & ~3U) : 0U;
    const unsigned documented = temp + taps + n - 1U;
    const unsigned ncoef = HELIUM_LAYOUT ? (taps + 3U) & ~3U : taps;
    q31_t *const state = slot_end(SLOT_STATE) - state_extra - documented;
    q31_t *const in = slot_end(SLOT_INPUT) - input_extra - n;
    q31_t *const coef = slot_end(SLOT_COEF) - ncoef;
    const q31_t *const x = &Q31F_X[t->x];
    arm_fir_instance_q31 s;

    for (unsigned i = 0; i < SLOT_WORDS; ++i)
    {
        arena[SLOT_STATE][i] = STATE_CANARY;
        arena[SLOT_INPUT][i] = INPUT_PAD;
        arena[SLOT_COEF][i] = 0;
    }
    memcpy(coef, &Q31F_C[t->c], taps * sizeof(q31_t));
    for (unsigned i = 0; i < sizeof(out) / sizeof(out[0]); ++i)
        out[i] = OUT_CANARY;
    memset(r, 0, sizeof(*r));
    r->documented = documented;

    if (setjmp(recover_env) != 0)
    {
        switch (faulting_slot())
        {
        case SLOT_STATE: return RUN_STATE;
        case SLOT_INPUT: return RUN_INPUT;
        case SLOT_COEF: return RUN_COEF;
        default: return RUN_OTHER;
        }
    }
    armed = 1;
    protect();
    arm_fir_init_q31(&s, (uint16_t)taps, coef, state, n);
    for (unsigned i = 0; i < documented; ++i)
    {
        if (state[i] != 0 && !r->wrong)
        {
            r->wrong = 3;
            r->index = i;
        }
    }
    for (unsigned k = 0; k < CALLS; ++k)
    {
        memcpy(in, x + k * n, n * sizeof(q31_t));
        arm_fir_q31(&s, in, &out[OUT_GUARD + k * n], n);
        for (unsigned i = 0; i + 1U < taps; ++i)
        {
            const int idx = (int)((k + 1U) * n + i) - (int)(taps - 1U);
            const q31_t want = idx < 0 ? 0 : x[idx];
            if (state[temp + i] != want && !r->wrong)
            {
                r->wrong = 2;
                r->call = k;
                r->index = i;
                r->got = (long)state[temp + i];
                r->want = (long)want;
            }
        }
        if (memcmp(in, x + k * n, n * sizeof(q31_t)) != 0)
            r->outside = 1;
    }
    armed = 0;
    ARM_MPU_Disable();

    for (unsigned i = 0; i < state_extra; ++i)
        r->state_written += slot_end(SLOT_STATE)[-1 - (int)i] != STATE_CANARY;
    for (unsigned i = 1; i <= PRE; ++i)
        r->outside |= state[-(int)i] != STATE_CANARY;
    for (unsigned i = 0; i < OUT_GUARD; ++i)
        r->outside |= out[i] != OUT_CANARY || out[OUT_GUARD + t->len + i] != OUT_CANARY;
    r->outside |= memcmp(coef, &Q31F_C[t->c], taps * sizeof(q31_t)) != 0;
    r->outside |= s.numTaps != taps || s.pCoeffs != coef || s.pState != state;
    for (unsigned i = 0; i < t->len && !r->wrong; ++i)
    {
        if (out[OUT_GUARD + i] != Q31F_EXPECTED[t->e + i])
        {
            r->wrong = 1;
            r->call = i / (n ? n : 1U);
            r->index = i;
            r->got = (long)out[OUT_GUARD + i];
            r->want = (long)Q31F_EXPECTED[t->e + i];
        }
    }
    return RUN_OK;
}

/* Returns 0 when the case could be measured. */
static int run_case(const q31f_case_t *t, result_t *r)
{
    unsigned state_extra = 0, input_extra = 0;
    for (;;)
    {
        const int rc = run_once(t, state_extra, input_extra, r);
        armed = 0;
        ARM_MPU_Disable();
        if (rc == RUN_OK)
            break;
        if (rc == RUN_STATE && state_extra < MAX_EXTRA)
            ++state_extra;
        else if (rc == RUN_INPUT && input_extra < MAX_EXTRA)
            ++input_extra;
        else
        {
            printf("FAIL: arm_fir_q31 numTaps=%u blockSize=%lu %s, address 0x%08lx (%u state and %u input words added)\n",
                   t->a, (unsigned long)t->n,
                   rc == RUN_COEF ? "reads past the coefficients"
                   : rc == RUN_OTHER ? "faults outside the guards" : "still faults",
                   (unsigned long)fault_addr, state_extra, input_extra);
            return 1;
        }
    }
    r->state_extra = state_extra;
    r->input_extra = input_extra;
    return 0;
}

int main(void)
{
    static const char *const RANGE[RANGES] = {"1-4", "5-8", "9-12", "13-16", "17-20", "21-24", "25-28", "29-32",
                                              "33-40"};
    unsigned total[RANGES] = {0}, bound[RANGES] = {0}, touched[RANGES] = {0}, written[RANGES] = {0},
             input[RANGES] = {0};
    unsigned passed = 0, bound_cases = 0, wrong_cases = 0;
    const unsigned cases = sizeof(Q31F_CASES) / sizeof(Q31F_CASES[0]);

    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    if (!guards_work())
        return 1;
    for (unsigned i = 0; i < cases; ++i)
    {
        const q31f_case_t *t = &Q31F_CASES[i];
        result_t r;
        if (!case_valid(t))
        {
            printf("FAIL: case %u is invalid\n", i);
            return 1;
        }
        if (run_case(t, &r))
            return 1;
        const unsigned range = (t->a - 1U) / 4U < RANGES ? (t->a - 1U) / 4U : RANGES - 1U;
        const int out_of_bounds = r.state_extra || r.state_written || r.input_extra || r.outside;
        total[range]++;
        if (out_of_bounds)
        {
            if (bound_cases++ == 0U)
                printf("FAIL: arm_fir_q31 numTaps=%u blockSize=%lu touches %u state words past the documented %u "
                       "(%u written) and %u input words past the block%s\n", t->a, (unsigned long)t->n,
                       r.state_extra, r.documented, r.state_written, r.input_extra,
                       r.outside ? "; a canary, an input or the instance changed" : "");
            bound[range]++;
            touched[range] = r.state_extra > touched[range] ? r.state_extra : touched[range];
            written[range] = r.state_written > written[range] ? r.state_written : written[range];
            input[range] = r.input_extra > input[range] ? r.input_extra : input[range];
        }
        if (r.wrong && wrong_cases++ == 0U)
        {
            if (r.wrong == 3)
                printf("FAIL: arm_fir_init_q31 numTaps=%u blockSize=%lu left state word %u uncleared\n", t->a,
                       (unsigned long)t->n, r.index);
            else
                printf("FAIL: arm_fir_q31 numTaps=%u blockSize=%lu call %u %s %u got %ld expected %ld\n", t->a,
                       (unsigned long)t->n, r.call, r.wrong == 1 ? "output" : "state", r.index, r.got, r.want);
        }
        passed += !out_of_bounds && !r.wrong;
    }
    if (bound_cases)
    {
        for (unsigned k = 0; k < RANGES; ++k)
            printf("taps %s: %u of %u cases; past the state up to %u words touched, %u written; past the input up "
                   "to %u words\n", RANGE[k], bound[k], total[k], touched[k], written[k], input[k]);
        printf("FAIL: arm_fir_q31 %u of %u cases touch memory outside the documented buffers\n", bound_cases, cases);
    }
    if (wrong_cases)
        printf("FAIL: arm_fir_q31 %u of %u cases give a wrong output or state\n", wrong_cases, cases);
    if (bound_cases || wrong_cases)
        return 1;
    printf("PASS: %u FIR q31 state-bound cases (%s)\n", passed, FIRQ31_IMAGE);
    return 0;
}
