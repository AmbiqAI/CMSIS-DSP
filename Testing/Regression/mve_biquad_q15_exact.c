/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: arm_biquad_cascade_df1_q15 gives the plain C path's
 * result bit for bit at every blockSize, and reads and writes only its
 * blockSize input and output samples, its 6 * numStages coefficients and its
 * 4 * numStages state words.
 *
 * The cases and expected values come from run_mve_biquad_q15_exact.py, which
 * computes the plain C arithmetic in Python integers. Each case initializes
 * an instance and makes a call, a zero-length call and a second call on it,
 * so the state carried between calls is checked; the final state is compared
 * as well (a negative control leaves the zero-length call out). Each case runs twice: with every buffer ending at an
 * MPU-inaccessible guard, and with every buffer starting right after one.
 * The bytes on the other side of each buffer are canaries. A guard that
 * faults is opened and the call resumes, so one run names every buffer the
 * kernel leaves and still compares the values.
 */
#include "ARMCM55.h"
#include "dsp/filtering_functions.h"
#include <stdio.h>
#include <string.h>

#include "regression_checks.h"

#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
#define BQ15_PATH 0
#elif defined(ARM_MATH_DSP)
#define BQ15_PATH 1
#else
#define BQ15_PATH 2
#endif
#if !defined(BQ15_EXPECTED_PATH) || (BQ15_PATH != BQ15_EXPECTED_PATH)
#error This image does not compile the kernel path its runner asked for.
#endif

typedef struct {
    uint8_t stages;
    int8_t shift;
    uint8_t n;      /* blockSize of each of the two calls */
    uint8_t seeded; /* the state is loaded from Q15B_X[s] after the init */
    uint8_t zero;   /* a call with blockSize 0 is made between the two calls */
    uint16_t x, c, s;
    uint32_t e;     /* 2 * n outputs, then the 4 * stages final state words */
} bq15_case_t;

#include "biquad_q15_cases.h"

extern void regression_console_init(void);

enum { SLOT_IN, SLOT_OUT, SLOT_STATE, SLOT_COEF, SLOTS };
enum { OK, INVALID, ACCESS, WROTE, OUTPUT, STATE, ZERO_LENGTH, KINDS };

#define DATA_BYTES 256U
#define GUARD_BYTES REGRESSION_GUARD_BYTES(DATA_BYTES)
#define SLOT_BYTES (2U * DATA_BYTES + GUARD_BYTES)
#define CANARY 0x5AU
#define UNKNOWN_SLOT SLOTS

static const char *const SLOT_NAMES[SLOTS + 1] = {"input", "output", "state", "coefficients", "guards"};
static const char *const SIDES[2] = {"past the end of", "before the start of"};
static const char *const PATHS[3] = {"helium", "dsp", "plain C"};

/* Each slot is DATA_BYTES, a guard, DATA_BYTES: a buffer ends at the guard or starts after it. */
static uint8_t arena[SLOTS * SLOT_BYTES] __ALIGNED(32);
static uint8_t snapshot[SLOT_BYTES];
static volatile uint32_t armed, touched;

/* A run's guard faults (one bit per slot, and the call of the first one) and its first other failure. */
typedef struct {
    uint32_t guards;
    unsigned guard_call, placement, call, slot, index;
    int got, expected;
} failure_t;

static uintptr_t guard_of(unsigned slot)
{
    return (uintptr_t)arena + slot * SLOT_BYTES + DATA_BYTES;
}

/* Maps everything except the guards in mask; the slots are in address order. No background map. */
static void guards_program(uint32_t mask)
{
    uint32_t region = 0;
    uintptr_t base = 0;

    ARM_MPU_Disable();
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    for (unsigned slot = 0; slot < SLOTS; slot++) {
        if ((mask & (1UL << slot)) != 0U) {
            ARM_MPU_SetRegion(region++, ARM_MPU_RBAR(base, ARM_MPU_SH_NON, 0, 1, 0),
                              ARM_MPU_RLAR(guard_of(slot) - 1U, 0));
            base = guard_of(slot) + GUARD_BYTES;
        }
    }
    ARM_MPU_SetRegion(region++, ARM_MPU_RBAR(base, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(UINT32_MAX, 0));
    while (region <= SLOTS) {
        ARM_MPU_ClrRegion(region++);
    }
    armed = mask;
    if (mask != 0U) {
        ARM_MPU_Enable(0);
    }
}

/* Opens the guard that faulted and returns to the faulting instruction. A fault that names no armed guard opens
 * all of them, so the handler cannot be entered forever. */
void MemManage_Handler(void)
{
    const uint32_t status = SCB->CFSR;
    const uintptr_t address = SCB->MMFAR;
    uint32_t slot = UNKNOWN_SLOT;

    ARM_MPU_Disable();
    if ((status & SCB_CFSR_MMARVALID_Msk) != 0U && address >= (uintptr_t)arena
        && address < (uintptr_t)arena + sizeof(arena)) {
        slot = (uint32_t)((address - (uintptr_t)arena) / SLOT_BYTES);
    }
    SCB->CFSR = status;
    if (slot != UNKNOWN_SLOT && (armed & (1UL << slot)) != 0U) {
        touched |= 1UL << slot;
        guards_program(armed & ~(1UL << slot));
    } else {
        touched |= 1UL << UNKNOWN_SLOT;
        guards_program(0U);
    }
}

/* Nonzero when a read of the first and of the last byte of every guard faults and names that guard only. */
static int guards_fault(void)
{
    for (unsigned slot = 0; slot < SLOTS; slot++) {
        for (unsigned end = 0; end < 2U; end++) {
            touched = 0;
            guards_program((1UL << SLOTS) - 1U);
            (void)*(volatile const uint8_t *)(guard_of(slot) + (end != 0U ? GUARD_BYTES - 1U : 0U));
            guards_program(0U);
            if (touched != (1UL << slot)) {
                return 0;
            }
        }
    }
    return 1;
}

static void *place(unsigned slot, uint32_t bytes, unsigned placement)
{
    return (void *)(placement == 0U ? guard_of(slot) - bytes : guard_of(slot) + GUARD_BYTES);
}

static void fill_slot(unsigned slot)
{
    memset(arena + slot * SLOT_BYTES, CANARY, SLOT_BYTES);
}

/* Nonzero when a data byte of the slot outside [buffer, buffer + bytes) is not the canary. */
static int slot_written(unsigned slot, const void *buffer, uint32_t bytes)
{
    const uint8_t *const base = arena + slot * SLOT_BYTES;
    const uint8_t *const first = (const uint8_t *)buffer;

    for (uint32_t i = 0; i < SLOT_BYTES; i++) {
        const int in_guard = i >= DATA_BYTES && i < DATA_BYTES + GUARD_BYTES;
        const int in_buffer = &base[i] >= first && &base[i] < first + bytes;
        if (!in_guard && !in_buffer && base[i] != CANARY) {
            return 1;
        }
    }
    return 0;
}

static int run_case(const bq15_case_t *t, unsigned placement, failure_t *f)
{
    const uint32_t n = t->n, ncoef = 6U * t->stages, nstate = 4U * t->stages;
    const uint32_t nx = sizeof(Q15B_X) / sizeof(Q15B_X[0]);
    arm_biquad_casd_df1_inst_q15 S;

    f->placement = placement;
    if (t->stages == 0U || 2U * n > DATA_BYTES || 2U * ncoef > DATA_BYTES || 2U * nstate > DATA_BYTES
        || t->x + 2U * n > nx || t->s + nstate > nx || t->c + ncoef > sizeof(Q15B_C) / sizeof(Q15B_C[0])
        || t->e + 2U * n + nstate > sizeof(Q15B_EXPECTED) / sizeof(Q15B_EXPECTED[0])) {
        return INVALID;
    }

    q15_t *const coef = place(SLOT_COEF, 2U * ncoef, placement);
    q15_t *const state = place(SLOT_STATE, 2U * nstate, placement);
    fill_slot(SLOT_COEF);
    fill_slot(SLOT_STATE);
    memcpy(coef, &Q15B_C[t->c], 2U * ncoef);
    arm_biquad_cascade_df1_init_q15(&S, t->stages, coef, state, t->shift);
    if (t->seeded != 0U) {
        memcpy(state, &Q15B_X[t->s], 2U * nstate);
    }

    /* Calls 0 and 2 take the two halves of the input; call 1 has blockSize 0. */
    for (unsigned call = 0; call < 3U; call++) {
        const uint32_t len = (call == 1U) ? 0U : n;
        const q15_t *const x = &Q15B_X[t->x + (call == 2U ? n : 0U)];
        const q15_t *const e = &Q15B_EXPECTED[t->e + (call == 2U ? n : 0U)];
        q15_t *const src = place(SLOT_IN, 2U * len, placement);
        q15_t *const dst = place(SLOT_OUT, 2U * len, placement);

        if (call == 1U && t->zero == 0U) {
            continue;
        }
        f->call = call;
        fill_slot(SLOT_IN);
        fill_slot(SLOT_OUT);
        memcpy(src, x, 2U * len);
        memcpy(snapshot, arena + SLOT_STATE * SLOT_BYTES, SLOT_BYTES);

        touched = 0;
        guards_program((1UL << SLOTS) - 1U);
        arm_biquad_cascade_df1_q15(&S, src, dst, len);
        guards_program(0U);

        if (touched != 0U && f->guards == 0U) {
            f->guard_call = call;
        }
        f->guards |= touched;
        if (slot_written(SLOT_IN, src, 2U * len) || memcmp(src, x, 2U * len) != 0) {
            f->slot = SLOT_IN;
            return WROTE;
        }
        if (slot_written(SLOT_OUT, dst, 2U * len)) {
            f->slot = SLOT_OUT;
            return WROTE;
        }
        if (slot_written(SLOT_STATE, state, 2U * nstate)) {
            f->slot = SLOT_STATE;
            return WROTE;
        }
        if (slot_written(SLOT_COEF, coef, 2U * ncoef) || memcmp(coef, &Q15B_C[t->c], 2U * ncoef) != 0) {
            f->slot = SLOT_COEF;
            return WROTE;
        }
        if (len == 0U && memcmp(snapshot, arena + SLOT_STATE * SLOT_BYTES, SLOT_BYTES) != 0) {
            return ZERO_LENGTH;
        }
        for (uint32_t i = 0; i < len; i++) {
            if (dst[i] != e[i]) {
                f->index = i;
                f->got = dst[i];
                f->expected = e[i];
                return OUTPUT;
            }
        }
    }
    for (uint32_t i = 0; i < nstate; i++) {
        const q15_t expected = Q15B_EXPECTED[t->e + 2U * n + i];
        if (state[i] != expected) {
            f->index = i;
            f->got = state[i];
            f->expected = expected;
            return STATE;
        }
    }
    return OK;
}

static void report(const bq15_case_t *t, int kind, unsigned slot, const failure_t *f)
{
    printf("FAIL: arm_biquad_cascade_df1_q15 stages=%u postShift=%d n=%u call %u ", t->stages, t->shift, t->n,
           kind == ACCESS ? f->guard_call : f->call);
    switch (kind) {
    case ACCESS:
        printf("accessed memory %s the %s\n", SIDES[f->placement], SLOT_NAMES[slot]);
        break;
    case WROTE:
        printf("wrote outside the %s (%s the guard)\n", SLOT_NAMES[f->slot],
               f->placement == 0U ? "buffer ends at" : "buffer starts after");
        break;
    case OUTPUT:
        printf("output %u got %d expected %d\n", f->index, f->got, f->expected);
        break;
    case STATE:
        printf("state %u got %d expected %d\n", f->index, f->got, f->expected);
        break;
    case ZERO_LENGTH:
        printf("with blockSize 0 changed the state\n");
        break;
    default:
        printf("is invalid\n");
        break;
    }
}

int main(void)
{
    static uint8_t reported[KINDS][2][SLOTS + 1];
    const unsigned total = sizeof(Q15B_CASES) / sizeof(Q15B_CASES[0]);
    unsigned passed = 0, counts[KINDS] = {0};

    regression_console_init();
    if (((MPU->TYPE >> 8) & 0xffU) <= SLOTS) {
        printf("FAIL: the MPU has fewer than %u regions\n", SLOTS + 1U);
        return 1;
    }
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    for (uint32_t region = 0; region < ((MPU->TYPE >> 8) & 0xffU); region++) {
        ARM_MPU_ClrRegion(region);
    }
    if (!guards_fault()) {
        printf("FAIL: a read of a guard does not fault\n");
        return 1;
    }
    for (unsigned i = 0; i < total; i++) {
        const bq15_case_t *t = &Q15B_CASES[i];
        int failed = 0;
        for (unsigned placement = 0; placement < 2U; placement++) {
            failure_t f = {0};
            const int kind = run_case(t, placement, &f);
            if (f.guards != 0U) {
                failed = 1;
                counts[ACCESS]++;
                for (unsigned slot = 0; slot <= SLOTS; slot++) {
                    if ((f.guards & (1UL << slot)) != 0U && reported[ACCESS][placement][slot] == 0U) {
                        reported[ACCESS][placement][slot] = 1U;
                        report(t, ACCESS, slot, &f);
                    }
                }
            }
            if (kind != OK) {
                const unsigned slot = (kind == WROTE) ? f.slot : 0U;
                failed = 1;
                counts[kind]++;
                if (reported[kind][placement][slot] == 0U) {
                    reported[kind][placement][slot] = 1U;
                    report(t, kind, slot, &f);
                }
            }
        }
        passed += failed ? 0U : 1U;
    }
    if (passed != total) {
        printf("FAIL: runs by kind: invalid %u, guard %u, canary %u, output %u, state %u, zero-length %u\n",
               counts[INVALID], counts[ACCESS], counts[WROTE], counts[OUTPUT], counts[STATE], counts[ZERO_LENGTH]);
        printf("FAIL: arm_biquad_cascade_df1_q15 %u of %u cases (%s)\n", total - passed, total, PATHS[BQ15_PATH]);
        return 1;
    }
    printf("PASS: %u Q15 biquad exactness cases (%s)\n", passed, PATHS[BQ15_PATH]);
    return 0;
}
