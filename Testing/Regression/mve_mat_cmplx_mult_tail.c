/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the complex matrix products stay inside their inputs.
 *
 * arm_mat_cmplx_mult_f32, _f16, _q31 and _q15 multiply an A of rows x inner by
 * a B of inner x cols. A and B each end at an MPU-inaccessible guard, so a
 * read past either faults. The Helium kernels loaded the last partial block
 * of a row of A as a whole vector (q15: gathered four rows of B for it) and
 * multiplied what they read past the row by zeroed lanes: an out-of-bounds
 * read on the last row and, in the float kernels, NaN in a row whose
 * successor starts with an infinity or a NaN.
 *
 * The cases, the inputs' generator and the expected outputs come from
 * run_mve_mat_cmplx_mult_tail.py, which computes the outputs exactly: the
 * float inputs are small multiples of 1/4, so every sum is exact in any
 * order. A float output must have the expected bits, a zero of either sign
 * for a zero and any NaN for a NaN. The float kernels also run with an
 * infinity or a NaN at the start of every second row of A.
 *
 * A MemManage fault is recovered by rewriting the stacked return address. The
 * case is then counted as reading past that matrix and runs again without the
 * guards, so one run reports every kernel's bounds and outputs.
 */
#include "ARMCM55.h"
#include "dsp/matrix_functions.h"
#include "dsp/matrix_functions_f16.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#if defined(ARM_MATH_MVEF) && defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
#define HELIUM_IMAGE 1
#else
#define HELIUM_IMAGE 0
#endif
#if HELIUM_IMAGE != TAIL_EXPECT_HELIUM
#error The image does not select the paths the runner asked for.
#endif
#if defined(ARM_FLOAT16_SUPPORTED) != TAIL_EXPECT_F16
#error The image does not have the float16 support the runner asked for.
#endif
#if HELIUM_IMAGE && TAIL_EXPECT_F16 && !defined(ARM_MATH_MVE_FLOAT16)
#error The Helium image does not select the Helium float16 kernel.
#endif

enum { K_F32, K_F16, K_Q31, K_Q15, KERNELS };
enum { V_FINITE, V_INF_ODD, V_NAN_ODD, V_INF_EVEN, V_NAN_EVEN, VARIANTS };

typedef struct {
    uint8_t kernel, rows, inner, cols, variant;
    uint32_t expected; /* first word in TAIL_EXPECTED */
} tail_case_t;

#include "mat_cmplx_tail_cases.h"

extern void regression_console_init(void);

#define GRANULE 32U
#define ROUND_UP(bytes) (((bytes) + GRANULE - 1U) & ~(GRANULE - 1U))
#define A_SLOT_BYTES ROUND_UP(2U * TAIL_MAX_ROWS * TAIL_MAX_INNER * sizeof(uint32_t))
#define B_SLOT_BYTES ROUND_UP(2U * TAIL_MAX_INNER * TAIL_MAX_COLS * sizeof(uint32_t))
#define OUT_MAX_BYTES (2U * TAIL_MAX_ROWS * TAIL_MAX_COLS * sizeof(uint32_t))
#define GUARD_BYTES REGRESSION_GUARD_BYTES(A_SLOT_BYTES)
#define A_END (A_SLOT_BYTES)
#define B_END (A_END + GUARD_BYTES + B_SLOT_BYTES)
#define ARENA_BYTES (B_END + GUARD_BYTES)
#define CANARY 0x5AU
#define CANARY_BYTES 16U
#define REGIONS 3U
#define FPSCR_LTPSIZE_MASK (7UL << 16)
#define FPSCR_LTPSIZE_NONE (4UL << 16)

_Static_assert(GUARD_BYTES % GRANULE == 0U, "the guards must start on an MPU granule");

enum { RUN_OK, RUN_PAST_A, RUN_PAST_B, RUN_OTHER };

typedef struct {
    int guard;       /* RUN_PAST_A or RUN_PAST_B when the guarded run faulted there */
    int wrong;       /* the status, a canary or an output is wrong */
    uint32_t element, got, want; /* the first wrong output */
} result_t;

static const uint8_t ELEMENT[KERNELS] = {sizeof(float32_t), sizeof(uint16_t), sizeof(q31_t), sizeof(q15_t)};
static const char *const KERNEL_NAME[KERNELS] = {"arm_mat_cmplx_mult_f32", "arm_mat_cmplx_mult_f16",
                                                 "arm_mat_cmplx_mult_q31", "arm_mat_cmplx_mult_q15"};
static const char *const VARIANT_NAME[VARIANTS] = {"finite", "inf-odd", "nan-odd", "inf-even", "nan-even"};

/* [A | guard | B | guard]: each matrix ends where its guard starts. */
static uint8_t arena[ARENA_BYTES] __ALIGNED(32);
static uint8_t out_slot[CANARY_BYTES + OUT_MAX_BYTES + CANARY_BYTES] __ALIGNED(4);
static q15_t scratch[2U * TAIL_MAX_INNER * TAIL_MAX_COLS + CANARY_BYTES / sizeof(q15_t)];
static jmp_buf recover_env;
static volatile uint32_t fault_addr, fault_addr_valid, fault_pc, armed;
static arm_status last_status;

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
    fault_pc = frame[6];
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

/* Map everything except the two guards. No background map. */
static void protect(void)
{
    const uintptr_t a = (uintptr_t)arena;
    const uintptr_t span[REGIONS][2] = {
        {0U, a + A_END},
        {a + A_END + GUARD_BYTES, a + B_END},
        {a + B_END + GUARD_BYTES, 0U},
    };
    ARM_MPU_Disable();
    for (uint32_t region = 0; region < ((MPU->TYPE >> 8) & 0xffU); ++region)
    {
        ARM_MPU_ClrRegion(region);
    }
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    for (uint32_t region = 0; region < REGIONS; ++region)
    {
        ARM_MPU_SetRegion(region, ARM_MPU_RBAR(span[region][0], ARM_MPU_SH_NON, 0, 1, 0),
                          ARM_MPU_RLAR(span[region][1] - 1U, 0));
    }
    ARM_MPU_Enable(0);
}

/* The guard that holds the last fault address. A vector access that straddles
 * the start of a guard may be reported at its first byte, up to 16 bytes
 * below the guard. */
static int faulting_guard(void)
{
    const uintptr_t a = (uintptr_t)arena, f = fault_addr;
    if (!fault_addr_valid)
        return RUN_OTHER;
    if (f >= a + A_END - 16U && f < a + A_END + GUARD_BYTES)
        return RUN_PAST_A;
    if (f >= a + B_END - 16U && f < a + B_END + GUARD_BYTES)
        return RUN_PAST_B;
    return RUN_OTHER;
}

/* A read of the first and of the last word of each guard must fault and be
 * attributed to that guard; otherwise no case below proves anything. */
static int guards_work(void)
{
    static const struct { uint32_t first; int guard; } probe[] = {{A_END, RUN_PAST_A}, {B_END, RUN_PAST_B}};
    if (((MPU->TYPE >> 8) & 0xffU) < REGIONS)
    {
        printf("FAIL: the MPU has fewer than %u regions\n", REGIONS);
        return 0;
    }
    for (unsigned i = 0; i < sizeof(probe) / sizeof(probe[0]); ++i)
    {
        for (unsigned far = 0; far < 2U; ++far)
        {
            volatile const uint32_t *p = (const uint32_t *)(arena + probe[i].first + (far ? GUARD_BYTES - 4U : 0U));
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
            if (!faulted || faulting_guard() != probe[i].guard)
            {
                printf("FAIL: a read of guard %u at %p is not reported as its fault\n", i, (void *)p);
                return 0;
            }
        }
    }
    return 1;
}

static uint32_t next(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

/* Store the input a generator word stands for (element() of the runner). */
static void put(unsigned kernel, uint8_t *p, uint32_t i, uint32_t word)
{
    switch (kernel)
    {
    case K_F32:
    {
        const float32_t v = (float32_t)((int32_t)(word % 15U) - 7) * 0.25f;
        memcpy(p + i * sizeof(v), &v, sizeof(v));
        break;
    }
#if defined(ARM_FLOAT16_SUPPORTED)
    case K_F16:
    {
        const float16_t v = (float16_t)((float32_t)((int32_t)(word % 15U) - 7) * 0.25f);
        memcpy(p + i * sizeof(v), &v, sizeof(v));
        break;
    }
#endif
    case K_Q31:
    {
        const q31_t v = (q31_t)((word >> 4) ^ 0x08000000U) - 0x08000000;
        memcpy(p + i * sizeof(v), &v, sizeof(v));
        break;
    }
    default:
    {
        const q15_t v = (q15_t)((int32_t)((word >> 16) ^ 0x8000U) - 0x8000);
        memcpy(p + i * sizeof(v), &v, sizeof(v));
        break;
    }
    }
}

/* An infinity in the real part, or a NaN in the imaginary part, of the first
 * element of every second row (poisoned_rows() of the runner). */
static void poison(const tail_case_t *c, uint8_t *a)
{
    const unsigned parity = (c->variant == V_INF_ODD || c->variant == V_NAN_ODD) ? 1U : 0U;
    const int inf = c->variant == V_INF_ODD || c->variant == V_INF_EVEN;
    if (c->variant == V_FINITE)
        return;
    for (unsigned k = 1; k < c->rows; ++k)
    {
        const uint32_t i = 2U * k * c->inner + (inf ? 0U : 1U);
        if ((k & 1U) != parity)
            continue;
        if (c->kernel == K_F32)
        {
            const uint32_t bits = inf ? ((k & 2U) ? 0xff800000U : 0x7f800000U) : 0x7fc00000U;
            memcpy(a + i * sizeof(bits), &bits, sizeof(bits));
        }
        else
        {
            const uint16_t bits = inf ? ((k & 2U) ? 0xfc00U : 0x7c00U) : 0x7e00U;
            memcpy(a + i * sizeof(bits), &bits, sizeof(bits));
        }
    }
}

static arm_status call(const tail_case_t *c, void *a, void *b, void *d)
{
    switch (c->kernel)
    {
    case K_F32:
    {
        const arm_matrix_instance_f32 ma = {c->rows, c->inner, a}, mb = {c->inner, c->cols, b};
        arm_matrix_instance_f32 md = {c->rows, c->cols, d};
        return arm_mat_cmplx_mult_f32(&ma, &mb, &md);
    }
#if defined(ARM_FLOAT16_SUPPORTED)
    case K_F16:
    {
        const arm_matrix_instance_f16 ma = {c->rows, c->inner, a}, mb = {c->inner, c->cols, b};
        arm_matrix_instance_f16 md = {c->rows, c->cols, d};
        return arm_mat_cmplx_mult_f16(&ma, &mb, &md);
    }
#endif
    case K_Q31:
    {
        const arm_matrix_instance_q31 ma = {c->rows, c->inner, a}, mb = {c->inner, c->cols, b};
        arm_matrix_instance_q31 md = {c->rows, c->cols, d};
        return arm_mat_cmplx_mult_q31(&ma, &mb, &md);
    }
    default:
    {
        const arm_matrix_instance_q15 ma = {c->rows, c->inner, a}, mb = {c->inner, c->cols, b};
        arm_matrix_instance_q15 md = {c->rows, c->cols, d};
        return arm_mat_cmplx_mult_q15(&ma, &mb, &md, scratch);
    }
    }
}

static int case_valid(const tail_case_t *c)
{
    if (c->kernel >= KERNELS || c->variant >= VARIANTS)
        return 0;
#if !defined(ARM_FLOAT16_SUPPORTED)
    if (c->kernel == K_F16)
        return 0;
#endif
    if (c->variant != V_FINITE && c->kernel != K_F32 && c->kernel != K_F16)
        return 0;
    if (c->rows < 1U || c->rows > TAIL_MAX_ROWS || c->inner < 1U || c->inner > TAIL_MAX_INNER || c->cols < 1U
        || c->cols > TAIL_MAX_COLS)
        return 0;
    return c->expected <= sizeof(TAIL_EXPECTED) / sizeof(TAIL_EXPECTED[0])
           && 2U * c->rows * c->cols <= sizeof(TAIL_EXPECTED) / sizeof(TAIL_EXPECTED[0]) - c->expected;
}

/* One call, behind the guards or without them. */
static int run_once(const tail_case_t *c, int guarded)
{
    const uint32_t elem = ELEMENT[c->kernel];
    const uint32_t na = 2U * c->rows * c->inner, nb = 2U * c->inner * c->cols;
    uint8_t *const a = arena + A_END - na * elem;
    uint8_t *const b = arena + B_END - nb * elem;
    uint32_t state = 0x9E3779B9U ^ ((uint32_t)c->kernel << 24 | (uint32_t)c->rows << 16 | (uint32_t)c->inner << 8
                                    | c->cols);

    for (uint32_t i = 0; i < na; ++i)
        put(c->kernel, a, i, next(&state));
    for (uint32_t i = 0; i < nb; ++i)
        put(c->kernel, b, i, next(&state));
    poison(c, a);
    memset(out_slot, CANARY, sizeof(out_slot));
    memset(scratch, CANARY, sizeof(scratch));
    last_status = ARM_MATH_TEST_FAILURE;

    if (setjmp(recover_env) != 0)
    {
        return faulting_guard();
    }
    if (guarded)
    {
        armed = 1;
        protect();
    }
    last_status = call(c, a, b, out_slot + CANARY_BYTES);
    armed = 0;
    ARM_MPU_Disable();
    return RUN_OK;
}

static uint32_t word_at(const uint8_t *p, uint32_t elem, uint32_t i)
{
    uint32_t w = 0;
    uint16_t h = 0;
    if (elem == sizeof(w))
    {
        memcpy(&w, p + i * elem, sizeof(w));
        return w;
    }
    memcpy(&h, p + i * elem, sizeof(h));
    return h;
}

/* A float output matches any NaN for a NaN and a zero of either sign for a
 * zero; everything else matches by its bits. */
static int matches(unsigned kernel, uint32_t got, uint32_t want)
{
    const uint32_t mag = kernel == K_F32 ? 0x7fffffffU : 0x7fffU, inf = kernel == K_F32 ? 0x7f800000U : 0x7c00U;
    if (kernel == K_F32 || kernel == K_F16)
    {
        if ((want & mag) > inf)
            return (got & mag) > inf;
        if ((want & mag) == 0U)
            return (got & mag) == 0U;
    }
    return got == want;
}

/* Returns 0 when the case could be judged. */
static int run_case(const tail_case_t *c, result_t *r)
{
    const uint32_t elem = ELEMENT[c->kernel], outs = 2U * c->rows * c->cols;
    const uint8_t *const out = out_slot + CANARY_BYTES;
    const uint8_t *const scratch_end = (const uint8_t *)scratch + 2U * c->inner * c->cols * sizeof(q15_t);
    int rc = run_once(c, 1);

    armed = 0;
    ARM_MPU_Disable();
    r->guard = RUN_OK;
    r->wrong = 0;
    r->element = r->got = r->want = 0;
    if (rc == RUN_PAST_A || rc == RUN_PAST_B)
    {
        r->guard = rc;
        rc = run_once(c, 0);
    }
    if (rc != RUN_OK)
        return 1;
    if (last_status != ARM_MATH_SUCCESS)
        r->wrong = 1;
    for (uint32_t i = 0; i < CANARY_BYTES; ++i)
        r->wrong |= out_slot[i] != CANARY || out[outs * elem + i] != CANARY || scratch_end[i] != CANARY;
    for (uint32_t i = 0; i < outs; ++i)
    {
        const uint32_t got = word_at(out, elem, i), want = TAIL_EXPECTED[c->expected + i];
        if (!matches(c->kernel, got, want))
        {
            r->wrong = 1;
            r->element = i;
            r->got = got;
            r->want = want;
            break;
        }
    }
    return 0;
}

int main(void)
{
    static unsigned total[KERNELS], past[KERNELS][2], wrong[KERNELS], unjudged[KERNELS];
    unsigned passed = 0, failed = 0;

    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    if (!guards_work())
        return 1;
    for (unsigned i = 0; i < TAIL_CASE_COUNT; ++i)
    {
        const tail_case_t *c = &TAIL_CASES[i];
        result_t r;
        if (!case_valid(c))
        {
            printf("FAIL: case %u is invalid\n", i);
            return 1;
        }
        total[c->kernel]++;
        if (run_case(c, &r))
        {
            if (unjudged[c->kernel]++ == 0U)
                printf("FAIL: %s %ux%ux%u %s: faults outside the guards, address 0x%08lx, pc 0x%08lx\n",
                       KERNEL_NAME[c->kernel], c->rows, c->inner, c->cols, VARIANT_NAME[c->variant],
                       (unsigned long)fault_addr, (unsigned long)fault_pc);
            failed++;
            continue;
        }
        if (r.guard != RUN_OK && past[c->kernel][r.guard == RUN_PAST_B]++ == 0U)
            printf("FAIL: %s %ux%ux%u %s: reads past pSrc%c, address 0x%08lx, pc 0x%08lx\n", KERNEL_NAME[c->kernel],
                   c->rows, c->inner, c->cols, VARIANT_NAME[c->variant], r.guard == RUN_PAST_B ? 'B' : 'A',
                   (unsigned long)fault_addr, (unsigned long)fault_pc);
        if (r.wrong && wrong[c->kernel]++ == 0U)
            printf("FAIL: %s %ux%ux%u %s: element %lu is 0x%lx, expected 0x%lx\n", KERNEL_NAME[c->kernel], c->rows,
                   c->inner, c->cols, VARIANT_NAME[c->variant], (unsigned long)r.element, (unsigned long)r.got,
                   (unsigned long)r.want);
        passed += r.guard == RUN_OK && !r.wrong;
        failed += r.guard != RUN_OK || r.wrong;
    }
    for (unsigned k = 0; k < KERNELS; ++k)
    {
        for (unsigned m = 0; m < 2U; ++m)
        {
            if (past[k][m])
                printf("FAIL: %s %u of %u cases read past pSrc%c\n", KERNEL_NAME[k], past[k][m], total[k],
                       m ? 'B' : 'A');
        }
        if (wrong[k])
            printf("FAIL: %s %u of %u cases give a wrong output or status\n", KERNEL_NAME[k], wrong[k], total[k]);
        if (unjudged[k])
            printf("FAIL: %s %u of %u cases fault outside the guards\n", KERNEL_NAME[k], unjudged[k], total[k]);
    }
    if (failed)
        return 1;
    printf("PASS: %u complex matrix-product tail cases (%s)\n", passed, TAIL_IMAGE);
    return 0;
}
