/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: arm_fir_q15 and arm_fir_q7 give the plain C paths'
 * results bit for bit and stay inside their buffers, for every numTaps and
 * blockSize. The Helium paths for more than 32 (Q15) or 64 (Q7) taps computed
 * the last blockSize % 4 outputs from the wrong samples and copied 8 or 16
 * input samples for every 4 outputs, reading past the input and writing past
 * the state; every Helium path read the state past its numTaps + blockSize - 1
 * samples when numTaps was not a multiple of 8 (Q15) or 16 (Q7).
 *
 * The cases and expected outputs come from run_mve_fir_q15_q7_exact.py, which
 * computes them in Python integers. Each case initializes an instance and
 * makes two calls of blockSize samples on it, with a zero-length call between
 * them, then checks the outputs and the numTaps - 1 samples the kernel keeps
 * at the start of the state. The four buffers (state of the documented
 * length, input, coefficients padded with zeros to a whole Helium vector,
 * output) lie in four areas separated by MPU regions without access. A case
 * runs three times: with each buffer in the middle of its area, ending at the
 * region above it, and starting right after the region below it. An access
 * to a guard region is recorded and the case abandoned; the 128 bytes on each
 * mapped side of a buffer must keep their fill, which differs between the
 * areas, and the input and the coefficients their values. A failing kernel is
 * reported and the run continues, so a negative control shows every kind of
 * failure of every kernel.
 */
#include "ARMCM55.h"
#include "dsp/filtering_functions.h"
#include "regression_checks.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t kernel; /* 0 arm_fir_q15, 1 arm_fir_q7 */
    uint8_t mode;   /* 0 fine, 1 full, 2 boundary: selects the pools */
    uint8_t taps;
    uint8_t n;      /* blockSize of each call */
    uint8_t x, c;   /* offsets in the pools */
} firq_case_t;

#include "fir_q15_q7_cases.h"

extern void regression_console_init(void);

#define KERNELS 2U
#define AREA_BYTES 768U
#define MID_OFFSET 256U
#define WINDOW 128U
#define GUARD_BYTES REGRESSION_GUARD_BYTES(AREA_BYTES)
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

enum { STATE, INPUT, COEFFS, OUTPUT, AREAS };
enum { MID, HIGH, LOW, PLACEMENTS };
enum { ACCESS, STRAY, WRONG_OUTPUT, WRONG_STATE, WRONG_STATUS, INVALID, KINDS };

static const char *const NAMES[KERNELS] = {"arm_fir_q15", "arm_fir_q7"};
static const char *const MODES[3] = {"fine", "full", "boundary"};
static const char *const AREA_NAMES[AREAS] = {"state", "input", "coefficients", "output"};
static const char *const PLACEMENT_NAMES[PLACEMENTS] = {"middle", "high", "low"};
static const uint8_t ELEMENT[KERNELS] = {2U, 1U};
static const uint8_t LANES[KERNELS] = {8U, 16U};
/* One fill per area, so that samples copied past the end of another buffer do not pass for it. */
static const uint8_t FILL[AREAS] = {0x5AU, 0xA5U, 0x3CU, 0xC3U};

/* guard 0 | area 0 | guard 1 | ... | area 3 | guard 4 */
static uint8_t arena[(AREAS + 1U) * GUARD_BYTES + AREAS * AREA_BYTES] __ALIGNED(32);
static uint8_t fill_reference[AREAS][WINDOW];

static jmp_buf fault_env;
static volatile unsigned fault_armed;
static volatile uint32_t fault_address;
static unsigned first_reported[KERNELS][KINDS];

static uint8_t *guard_start(unsigned index)
{
    return arena + index * (GUARD_BYTES + AREA_BYTES);
}

static uint8_t *area_start(unsigned area)
{
    return guard_start(area) + GUARD_BYTES;
}

static void fault_recover(void)
{
    /* A fault inside a VPT block or a tail-predicated loop leaves its predication behind. */
#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
    __asm volatile("vmsr vpr, %0" : : "r"(0U));
#endif
    __set_FPSCR((__get_FPSCR() & ~(7U << 16)) | (4U << 16));
    longjmp(fault_env, 1);
}

/* An expected fault returns into fault_recover() through the stacked PC, with
 * the ICI/IT and ECI bits cleared so that the faulting instruction is abandoned. */
void firq_memmanage(uint32_t *frame)
{
    fault_address = (SCB->CFSR & SCB_CFSR_MMARVALID_Msk) != 0U ? SCB->MMFAR : 0U;
    SCB->CFSR = SCB->CFSR;
    if (!fault_armed) {
        printf("FAIL: MemManage fault outside a kernel call (MMFAR 0x%08lx)\n", (unsigned long)fault_address);
        exit(1);
    }
    fault_armed = 0;
    frame[6] = (uint32_t)fault_recover & ~1U;
    frame[7] = (frame[7] & ~0x0600FC00U) | (1UL << 24);
}

__attribute__((naked)) void MemManage_Handler(void)
{
    __asm volatile(
        "tst lr, #4\n"
        "ite eq\n"
        "mrseq r0, msp\n"
        "mrsne r0, psp\n"
        "b firq_memmanage\n");
}

/* Maps everything except the guards; returns 0 when the MPU has too few regions. */
static int protect_guards(void)
{
    if (((MPU->TYPE >> 8) & 0xffU) < AREAS + 2U) {
        return 0;
    }
    ARM_MPU_Disable();
    for (uint32_t region = 0; region < ((MPU->TYPE >> 8) & 0xffU); ++region) {
        ARM_MPU_ClrRegion(region);
    }
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    uint32_t base = 0;
    for (unsigned g = 0; g <= AREAS; g++) {
        const uint32_t guard = (uint32_t)(uintptr_t)guard_start(g);
        ARM_MPU_SetRegion(g, ARM_MPU_RBAR(base, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(guard - 1U, 0));
        base = guard + GUARD_BYTES;
    }
    ARM_MPU_SetRegion(AREAS + 1U, ARM_MPU_RBAR(base, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(UINT32_MAX, 0));
    ARM_MPU_Enable(0);
    return 1;
}

static int probe(const volatile uint8_t *address)
{
    if (setjmp(fault_env) != 0) {
        return 1;
    }
    fault_armed = 1;
    (void)*address;
    fault_armed = 0;
    return 0;
}

/* Both ends of every guard must fault, or the guarded runs prove nothing. */
static int guards_armed(void)
{
    for (unsigned g = 0; g <= AREAS; g++) {
        if (!probe(guard_start(g)) || !probe(guard_start(g) + GUARD_BYTES - 1U)) {
            printf("FAIL: MPU guard %u is not armed\n", g);
            return 0;
        }
    }
    for (unsigned a = 0; a < AREAS; a++) {
        if (probe(area_start(a)) || probe(area_start(a) + AREA_BYTES - 1U)) {
            printf("FAIL: the %s area is not accessible\n", AREA_NAMES[a]);
            return 0;
        }
    }
    return 1;
}

static uint8_t *place(unsigned area, unsigned placement, uint32_t bytes)
{
    if (placement == HIGH) {
        return area_start(area) + AREA_BYTES - bytes;
    }
    return area_start(area) + (placement == LOW ? 0U : MID_OFFSET);
}

/* The mapped bytes within WINDOW of the buffer still hold the fill. */
static int surroundings_kept(unsigned area, const uint8_t *buffer, uint32_t bytes)
{
    const uint8_t *start = area_start(area), *end = start + AREA_BYTES;
    const uint32_t below = (uint32_t)(buffer - start) < WINDOW ? (uint32_t)(buffer - start) : WINDOW;
    const uint32_t above = (uint32_t)(end - (buffer + bytes)) < WINDOW ? (uint32_t)(end - (buffer + bytes)) : WINDOW;
    return memcmp(buffer - below, fill_reference[area], below) == 0
        && memcmp(buffer + bytes, fill_reference[area], above) == 0;
}

static long element(const void *p, unsigned kernel, uint32_t i)
{
    return kernel == 0U ? (long)((const q15_t *)p)[i] : (long)((const q7_t *)p)[i];
}

/* Returns 1 when a call touched a guard. */
static int filter(const firq_case_t *t, void *state, const void *in, const void *coeffs, void *out,
                  arm_status *status)
{
    const uint32_t n = t->n;
    if (setjmp(fault_env) != 0) {
        return 1;
    }
    fault_armed = 1;
    if (t->kernel == 0U) {
        arm_fir_instance_q15 s;
        const q15_t *src = in;
        q15_t *dst = out;
        *status = arm_fir_init_q15(&s, t->taps, coeffs, state, n);
        if (*status == ARM_MATH_SUCCESS) {
            arm_fir_q15(&s, src, dst, n);
            arm_fir_q15(&s, src + n, dst + n, 0);
            arm_fir_q15(&s, src + n, dst + n, n);
        }
    } else {
        arm_fir_instance_q7 s;
        const q7_t *src = in;
        q7_t *dst = out;
        arm_fir_init_q7(&s, t->taps, coeffs, state, n);
        *status = ARM_MATH_SUCCESS;
        arm_fir_q7(&s, src, dst, n);
        arm_fir_q7(&s, src + n, dst + n, 0);
        arm_fir_q7(&s, src + n, dst + n, n);
    }
    fault_armed = 0;
    return 0;
}

/* Prints the first failure of each kind for each kernel. */
#define REPORT(kind, ...)                                                                   \
    do {                                                                                    \
        failed |= 1U << (kind);                                                             \
        if (first_reported[t->kernel][kind]++ == 0U) {                                      \
            printf("FAIL: %s taps=%u n=%u %s %s: ", NAMES[t->kernel], t->taps, t->n,        \
                   MODES[t->mode], PLACEMENT_NAMES[placement]);                             \
            printf(__VA_ARGS__);                                                            \
            printf("\n");                                                                   \
        }                                                                                   \
    } while (0)

/* Runs one placement of a case; returns the kinds of failure as a bit mask. */
static unsigned run_placement(const firq_case_t *t, unsigned placement, const void *x, const void *c,
                              const void *expected)
{
    const unsigned kernel = t->kernel, size = ELEMENT[kernel];
    const uint32_t taps = t->taps, n = t->n;
    /* arm_fir_q15 documents an even numTaps; an odd case has a zero last coefficient. */
    const uint32_t given = (kernel == 0U && (taps & 1U) != 0U) ? taps - 1U : taps;
    const uint32_t padded = (taps + LANES[kernel] - 1U) / LANES[kernel] * LANES[kernel];
    uint32_t state_len = taps + n - 1U;
    arm_status wanted = ARM_MATH_SUCCESS;
#if defined(ARM_MATH_LOOPUNROLL)
    if (kernel == 0U) {
        state_len++;
        if ((taps & 1U) != 0U) {
            wanted = ARM_MATH_ARGUMENT_ERROR;
        }
    }
#endif
    const uint32_t bytes[AREAS] = {state_len * size, 2U * n * size, padded * size, 2U * n * size};
    uint8_t *buffer[AREAS];
    unsigned failed = 0;

    for (unsigned a = 0; a < AREAS; a++) {
        memset(area_start(a), (int)FILL[a], AREA_BYTES);
        buffer[a] = place(a, placement, bytes[a]);
    }
    memcpy(buffer[INPUT], x, bytes[INPUT]);
    memset(buffer[COEFFS], 0, bytes[COEFFS]);
    memcpy(buffer[COEFFS], c, given * size);

    arm_status status = ARM_MATH_SUCCESS;
    if (filter(t, buffer[STATE], buffer[INPUT], buffer[COEFFS], buffer[OUTPUT], &status)) {
        const uint32_t address = fault_address;
        const uint8_t *first = guard_start(0);
        unsigned g = AREAS + 1U;
        if (address >= (uint32_t)(uintptr_t)first && address < (uint32_t)(uintptr_t)(arena + sizeof(arena))) {
            g = (address - (uint32_t)(uintptr_t)first) / (GUARD_BYTES + AREA_BYTES);
        }
        if (placement == HIGH && g >= 1U && g <= AREAS) {
            REPORT(ACCESS, "access past the end of the %s", AREA_NAMES[g - 1U]);
        } else if (placement == LOW && g < AREAS) {
            REPORT(ACCESS, "access before the start of the %s", AREA_NAMES[g]);
        } else {
            REPORT(ACCESS, "access to guard %u", g);
        }
        return failed;
    }
    if (status != wanted) {
        REPORT(WRONG_STATUS, "init returned %d", (int)status);
        return failed;
    }
    for (unsigned a = 0; a < AREAS; a++) {
        if (!surroundings_kept(a, buffer[a], bytes[a])) {
            REPORT(STRAY, "wrote outside the %s", AREA_NAMES[a]);
        }
    }
    if (memcmp(buffer[INPUT], x, bytes[INPUT]) != 0) {
        REPORT(STRAY, "wrote the input");
    }
    for (uint32_t i = 0; i < padded; i++) {
        if (element(buffer[COEFFS], kernel, i) != (i < given ? element(c, kernel, i) : 0L)) {
            REPORT(STRAY, "wrote the coefficients");
            break;
        }
    }
    if (status != ARM_MATH_SUCCESS) {
        /* A refused init leaves the state and the output alone. */
        for (unsigned a = STATE; a <= OUTPUT; a += OUTPUT - STATE) {
            for (uint32_t i = 0; i < bytes[a]; i++) {
                if (buffer[a][i] != FILL[a]) {
                    REPORT(STRAY, "a refused init wrote the %s", AREA_NAMES[a]);
                    break;
                }
            }
        }
        return failed;
    }
    for (uint32_t i = 0; i < 2U * n; i++) {
        if (element(buffer[OUTPUT], kernel, i) != element(expected, kernel, i)) {
            REPORT(WRONG_OUTPUT, "output %lu got %ld expected %ld", (unsigned long)i,
                   element(buffer[OUTPUT], kernel, i), element(expected, kernel, i));
            break;
        }
    }
    /* The kernel keeps the last numTaps - 1 samples at the start of the state. */
    for (uint32_t i = 0; i + 1U < taps; i++) {
        const uint32_t age = taps - 1U - i;
        const long kept = age <= 2U * n ? element(x, kernel, 2U * n - age) : 0L;
        if (element(buffer[STATE], kernel, i) != kept) {
            REPORT(WRONG_STATE, "state %lu got %ld expected %ld", (unsigned long)i,
                   element(buffer[STATE], kernel, i), kept);
            break;
        }
    }
    return failed;
}

int main(void)
{
    static const uint32_t EXPECTED_LEN[KERNELS] = {COUNT(FIRQ_Q15_EXPECTED), COUNT(FIRQ_Q7_EXPECTED)};
    unsigned passed = 0, total[KERNELS] = {0}, failed_cases[KERNELS] = {0}, by_kind[KERNELS][KINDS] = {{0}};
    uint32_t e[KERNELS] = {0};

    regression_console_init();
    for (unsigned a = 0; a < AREAS; a++) {
        memset(fill_reference[a], (int)FILL[a], WINDOW);
    }
    if (!protect_guards()) {
        printf("FAIL: the MPU has fewer than %u regions\n", AREAS + 2U);
        return 1;
    }
    if (!guards_armed()) {
        return 1;
    }
    for (unsigned i = 0; i < COUNT(FIRQ_CASES); i++) {
        const firq_case_t *t = &FIRQ_CASES[i];
        const unsigned k = t->kernel < KERNELS ? t->kernel : 0U;
        const uint32_t padded = k < KERNELS ? (t->taps + LANES[k] - 1U) / LANES[k] * LANES[k] : 0U;
        unsigned failed = 0;
        total[k]++;
        if (t->kernel >= KERNELS || t->mode > 2U || t->taps == 0U || t->n == 0U
            || (t->taps + t->n) * ELEMENT[k] > AREA_BYTES - MID_OFFSET - WINDOW
            || padded * ELEMENT[k] > AREA_BYTES - MID_OFFSET - WINDOW
            || t->x + 2U * t->n > COUNT(FIRQ_Q15_X[0]) || t->c + t->taps > COUNT(FIRQ_Q15_C[0])
            || e[k] + 2U * t->n > EXPECTED_LEN[k]) {
            failed = 1U << INVALID;
            if (first_reported[k][INVALID]++ == 0U) {
                printf("FAIL: %s case %u is invalid\n", NAMES[k], i);
            }
        } else {
            const void *x, *c, *expected;
            if (k == 0U) {
                x = &FIRQ_Q15_X[t->mode == 2U][t->x];
                c = &FIRQ_Q15_C[t->mode][t->c];
                expected = &FIRQ_Q15_EXPECTED[e[k]];
            } else {
                x = &FIRQ_Q7_X[t->mode == 2U][t->x];
                c = &FIRQ_Q7_C[t->mode][t->c];
                expected = &FIRQ_Q7_EXPECTED[e[k]];
            }
            for (unsigned placement = 0; placement < PLACEMENTS; placement++) {
                failed |= run_placement(t, placement, x, c, expected);
            }
            e[k] += 2U * t->n;
        }
        if (failed == 0U) {
            passed++;
            continue;
        }
        failed_cases[k]++;
        for (unsigned kind = 0; kind < KINDS; kind++) {
            by_kind[k][kind] += (failed >> kind) & 1U;
        }
    }
    unsigned failed_kernels = 0;
    for (unsigned k = 0; k < KERNELS; k++) {
        if (e[k] != EXPECTED_LEN[k] && failed_cases[k] == 0U) {
            printf("FAIL: %s cases use %lu of %lu expected outputs\n", NAMES[k], (unsigned long)e[k],
                   (unsigned long)EXPECTED_LEN[k]);
            failed_cases[k] = 1;
        }
        if (failed_cases[k] != 0U) {
            printf("INFO: %s cases with an access outside a buffer %u, a stray write %u, a wrong output %u, "
                   "a wrong state %u, a wrong init status %u, invalid %u\n", NAMES[k], by_kind[k][ACCESS],
                   by_kind[k][STRAY], by_kind[k][WRONG_OUTPUT], by_kind[k][WRONG_STATE], by_kind[k][WRONG_STATUS],
                   by_kind[k][INVALID]);
            printf("FAIL: %s %u of %u cases\n", NAMES[k], failed_cases[k], total[k]);
            failed_kernels++;
        }
    }
    if (failed_kernels != 0U) {
        printf("FAIL: %u of %u kernels\n", failed_kernels, KERNELS);
        return 1;
    }
    printf("PASS: %u FIR q15/q7 exactness cases (%s)\n", passed, FIRQ_IMAGE);
    return 0;
}
