/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the fixed-point matrix products stay inside their
 * buffers.
 *
 * arm_mat_mult_q31, arm_mat_mult_opt_q31, arm_mat_mult_q15 and arm_mat_mult_q7
 * multiply an A of rows x inner by a B of inner x cols; the last three keep
 * the transpose of B in a scratch buffer of inner x cols elements. A, B and
 * the scratch buffer each end at an MPU-inaccessible guard, so a read past any
 * of them faults. The Helium kernels loaded the last partial block of a row as
 * a whole vector and predicated only the multiply, and the generic transposes
 * gathered a whole vector of a column for its last partial block.
 * arm_mat_trans_q31 and arm_mat_trans_q15 run too, from a source that ends at
 * the second guard into a destination that ends at the third, and so do the
 * complex transposes arm_mat_cmplx_trans_q31, _q15, _f32 and _f16, which
 * gathered a whole vector for the last partial block of a column as well.
 *
 * The cases, the inputs' generator and the expected outputs come from
 * run_mve_mat_mult_tail.py, which computes the outputs in integers. A float
 * is given and compared by its bits.
 *
 * A MemManage fault is recovered by rewriting the stacked return address. The
 * case is then counted as reading past that matrix and runs again without
 * that guard, so one run reports every matrix a kernel reads past and its
 * outputs.
 */
#include "ARMCM55.h"
#include "dsp/matrix_functions.h"
#include "dsp/matrix_functions_f16.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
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
#if HELIUM_IMAGE && (!defined(ARM_MATH_MVEF) || !defined(ARM_MATH_MVE_FLOAT16))
#error The Helium image does not select the Helium float transposes.
#endif

enum {
    K_Q31, K_OPT_Q31, K_Q15, K_Q7, K_TRANS_Q31, K_TRANS_Q15,
    K_CMPLX_TRANS_Q31, K_CMPLX_TRANS_Q15, K_CMPLX_TRANS_F32, K_CMPLX_TRANS_F16, KERNELS
};
enum { G_A, G_B, G_S, GUARDS };

typedef struct {
    uint8_t kernel, rows, inner, cols;
    uint32_t expected; /* first word in TAIL_EXPECTED */
} tail_case_t;

#include "mat_mult_tail_cases.h"

extern void regression_console_init(void);

#define GRANULE 32U
#define ROUND_UP(bytes) (((bytes) + GRANULE - 1U) & ~(GRANULE - 1U))
#define CANARY 0x5AU
#define CANARY_BYTES 16U
#define A_SLOT_BYTES ROUND_UP(TAIL_MAX_ROWS * TAIL_MAX_INNER * sizeof(q31_t))
/* B and the scratch buffer hold a complex matrix of inner x cols too. */
#define B_SLOT_BYTES ROUND_UP(2U * TAIL_MAX_INNER * TAIL_MAX_COLS * sizeof(q31_t))
#define S_SLOT_BYTES ROUND_UP(2U * TAIL_MAX_INNER * TAIL_MAX_COLS * sizeof(q31_t) + CANARY_BYTES)
#define OUT_MAX_BYTES (TAIL_MAX_ROWS * TAIL_MAX_COLS * sizeof(q31_t))
#define GUARD_BYTES REGRESSION_GUARD_BYTES(A_SLOT_BYTES > S_SLOT_BYTES ? A_SLOT_BYTES : S_SLOT_BYTES)
#define A_END (A_SLOT_BYTES)
#define B_END (A_END + GUARD_BYTES + B_SLOT_BYTES)
#define S_END (B_END + GUARD_BYTES + S_SLOT_BYTES)
#define ARENA_BYTES (S_END + GUARD_BYTES)
#define ALL_GUARDS ((1U << GUARDS) - 1U)
#define FPSCR_LTPSIZE_MASK (7UL << 16)
#define FPSCR_LTPSIZE_NONE (4UL << 16)

_Static_assert(GUARD_BYTES % GRANULE == 0U, "the guards must start on an MPU granule");
_Static_assert(S_SLOT_BYTES >= B_SLOT_BYTES, "the guards are sized for the largest matrix");

enum { RUN_OK = GUARDS, RUN_OTHER };

typedef struct {
    unsigned past;   /* bit g: the run faulted at guard g */
    uint32_t addr[GUARDS], pc[GUARDS]; /* of that fault */
    int wrong;       /* the status, a canary or an output is wrong */
    uint32_t element, got, want; /* the first wrong output */
} result_t;

static const uint32_t GUARD_START[GUARDS] = {A_END, B_END, S_END};
static const uint8_t ELEMENT[KERNELS] = {sizeof(q31_t), sizeof(q31_t), sizeof(q15_t), sizeof(q7_t), sizeof(q31_t),
                                         sizeof(q15_t), sizeof(q31_t), sizeof(q15_t), sizeof(float32_t),
                                         sizeof(uint16_t)};
static const char *const KERNEL_NAME[KERNELS] = {
    "arm_mat_mult_q31", "arm_mat_mult_opt_q31", "arm_mat_mult_q15", "arm_mat_mult_q7", "arm_mat_trans_q31",
    "arm_mat_trans_q15", "arm_mat_cmplx_trans_q31", "arm_mat_cmplx_trans_q15", "arm_mat_cmplx_trans_f32",
    "arm_mat_cmplx_trans_f16"};
static const char *const PRODUCT_MATRIX[GUARDS] = {"pSrcA", "pSrcB", "pState"};
static const char *const TRANSPOSE_MATRIX[GUARDS] = {"", "pSrc", "pDst"};

/* [A | guard | B | guard | scratch | guard]: each buffer ends where its guard starts. */
static uint8_t arena[ARENA_BYTES] __ALIGNED(32);
static uint8_t out_slot[CANARY_BYTES + OUT_MAX_BYTES + CANARY_BYTES] __ALIGNED(4);
static jmp_buf recover_env;
static volatile uint32_t fault_addr, fault_addr_valid, fault_pc, armed;
static arm_status last_status;

static int is_transpose(unsigned kernel)
{
    return kernel >= K_TRANS_Q31;
}

/* The values of an element of B: two for a complex transpose. */
static uint32_t width(unsigned kernel)
{
    return kernel >= K_CMPLX_TRANS_Q31 ? 2U : 1U;
}

static const char *matrix_name(unsigned kernel, unsigned guard)
{
    return is_transpose(kernel) ? TRANSPOSE_MATRIX[guard] : PRODUCT_MATRIX[guard];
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

/* Map everything except the guards in mask. No background map. */
static void protect(unsigned mask)
{
    const uintptr_t a = (uintptr_t)arena;
    uintptr_t start = 0U;
    uint32_t region = 0;

    ARM_MPU_Disable();
    for (uint32_t r = 0; r < ((MPU->TYPE >> 8) & 0xffU); ++r)
    {
        ARM_MPU_ClrRegion(r);
    }
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    for (unsigned g = 0; g < GUARDS; ++g)
    {
        if ((mask & (1U << g)) == 0U)
            continue;
        ARM_MPU_SetRegion(region++, ARM_MPU_RBAR(start, ARM_MPU_SH_NON, 0, 1, 0),
                          ARM_MPU_RLAR(a + GUARD_START[g] - 1U, 0));
        start = a + GUARD_START[g] + GUARD_BYTES;
    }
    ARM_MPU_SetRegion(region, ARM_MPU_RBAR(start, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(0U - 1U, 0));
    ARM_MPU_Enable(0);
}

/* The guard that holds the last fault address, or RUN_OTHER. A vector access
 * that straddles the start of a guard may be reported at its first byte, up
 * to 16 bytes below the guard. */
static int faulting_guard(void)
{
    const uintptr_t a = (uintptr_t)arena, f = fault_addr;
    if (!fault_addr_valid)
        return RUN_OTHER;
    for (int g = 0; g < GUARDS; ++g)
    {
        if (f >= a + GUARD_START[g] - 16U && f < a + GUARD_START[g] + GUARD_BYTES)
            return g;
    }
    return RUN_OTHER;
}

/* A read of the first and of the last word of each guard must fault and be
 * attributed to that guard, alone and with the others, and must not fault
 * once the guard is off; otherwise no case below proves anything. */
static int guards_work(void)
{
    if (((MPU->TYPE >> 8) & 0xffU) < GUARDS + 1U)
    {
        printf("FAIL: the MPU has fewer than %u regions\n", GUARDS + 1U);
        return 0;
    }
    for (unsigned mask = 0; mask <= ALL_GUARDS; ++mask)
    {
        for (unsigned probe = 0; probe < 2U * GUARDS; ++probe)
        {
            const unsigned g = probe / 2U;
            volatile const uint32_t *p =
                (const uint32_t *)(arena + GUARD_START[g] + ((probe & 1U) ? GUARD_BYTES - 4U : 0U));
            const int want = (mask & (1U << g)) ? (int)g : RUN_OK;
            volatile int got = RUN_OK;
            if (setjmp(recover_env) == 0)
            {
                armed = 1;
                protect(mask);
                (void)*p;
            }
            else
            {
                got = faulting_guard();
            }
            armed = 0;
            ARM_MPU_Disable();
            if (got != want)
            {
                printf("FAIL: a read of guard %u at %p with guards 0x%x on is reported as %d\n", g, (void *)p, mask,
                       (int)got);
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
    const uint32_t elem = ELEMENT[kernel];
    if (kernel == K_CMPLX_TRANS_F32)
    {
        const uint32_t bits = 0x3F000000U | (word & 0x807FFFFFU);
        memcpy(p + i * sizeof(bits), &bits, sizeof(bits));
    }
    else if (kernel == K_CMPLX_TRANS_F16)
    {
        const uint16_t bits = (uint16_t)(0x3800U | ((word >> 16) & 0x83FFU));
        memcpy(p + i * sizeof(bits), &bits, sizeof(bits));
    }
    else if (elem == sizeof(q31_t))
    {
        const q31_t v = ((q31_t)((word >> 8) ^ 0x800000U) - 0x800000) * 16;
        memcpy(p + i * sizeof(v), &v, sizeof(v));
    }
    else if (elem == sizeof(q15_t))
    {
        const q15_t v = (q15_t)((int32_t)((word >> 16) ^ 0x8000U) - 0x8000);
        memcpy(p + i * sizeof(v), &v, sizeof(v));
    }
    else
    {
        p[i] = (uint8_t)(word >> 24);
    }
}

static arm_status call(const tail_case_t *c, void *a, void *b, void *s, void *d)
{
    switch (c->kernel)
    {
    case K_Q31:
    {
        const arm_matrix_instance_q31 ma = {c->rows, c->inner, a}, mb = {c->inner, c->cols, b};
        arm_matrix_instance_q31 md = {c->rows, c->cols, d};
        return arm_mat_mult_q31(&ma, &mb, &md);
    }
    case K_OPT_Q31:
    {
        const arm_matrix_instance_q31 ma = {c->rows, c->inner, a}, mb = {c->inner, c->cols, b};
        arm_matrix_instance_q31 md = {c->rows, c->cols, d};
        return arm_mat_mult_opt_q31(&ma, &mb, &md, s);
    }
    case K_Q15:
    {
        const arm_matrix_instance_q15 ma = {c->rows, c->inner, a}, mb = {c->inner, c->cols, b};
        arm_matrix_instance_q15 md = {c->rows, c->cols, d};
        return arm_mat_mult_q15(&ma, &mb, &md, s);
    }
    case K_Q7:
    {
        const arm_matrix_instance_q7 ma = {c->rows, c->inner, a}, mb = {c->inner, c->cols, b};
        arm_matrix_instance_q7 md = {c->rows, c->cols, d};
        return arm_mat_mult_q7(&ma, &mb, &md, s);
    }
    case K_TRANS_Q31:
    {
        const arm_matrix_instance_q31 mb = {c->inner, c->cols, b};
        arm_matrix_instance_q31 ms = {c->cols, c->inner, s};
        return arm_mat_trans_q31(&mb, &ms);
    }
    case K_TRANS_Q15:
    {
        const arm_matrix_instance_q15 mb = {c->inner, c->cols, b};
        arm_matrix_instance_q15 ms = {c->cols, c->inner, s};
        return arm_mat_trans_q15(&mb, &ms);
    }
    case K_CMPLX_TRANS_Q31:
    {
        const arm_matrix_instance_q31 mb = {c->inner, c->cols, b};
        arm_matrix_instance_q31 ms = {c->cols, c->inner, s};
        return arm_mat_cmplx_trans_q31(&mb, &ms);
    }
    case K_CMPLX_TRANS_Q15:
    {
        const arm_matrix_instance_q15 mb = {c->inner, c->cols, b};
        arm_matrix_instance_q15 ms = {c->cols, c->inner, s};
        return arm_mat_cmplx_trans_q15(&mb, &ms);
    }
    case K_CMPLX_TRANS_F32:
    {
        const arm_matrix_instance_f32 mb = {c->inner, c->cols, b};
        arm_matrix_instance_f32 ms = {c->cols, c->inner, s};
        return arm_mat_cmplx_trans_f32(&mb, &ms);
    }
#if defined(ARM_FLOAT16_SUPPORTED)
    case K_CMPLX_TRANS_F16:
    {
        const arm_matrix_instance_f16 mb = {c->inner, c->cols, b};
        arm_matrix_instance_f16 ms = {c->cols, c->inner, s};
        return arm_mat_cmplx_trans_f16(&mb, &ms);
    }
#endif
    default:
        return ARM_MATH_ARGUMENT_ERROR;
    }
}

static uint32_t outputs(const tail_case_t *c)
{
    return (uint32_t)(is_transpose(c->kernel) ? c->inner : c->rows) * c->cols * width(c->kernel);
}

static int case_valid(const tail_case_t *c)
{
    const uint32_t pool = sizeof(TAIL_EXPECTED) / sizeof(TAIL_EXPECTED[0]);
    if (c->kernel >= KERNELS)
        return 0;
#if !defined(ARM_FLOAT16_SUPPORTED)
    if (c->kernel == K_CMPLX_TRANS_F16)
        return 0;
#endif
    if (c->rows < 1U || c->rows > TAIL_MAX_ROWS || c->inner < 1U || c->inner > TAIL_MAX_INNER || c->cols < 1U
        || c->cols > TAIL_MAX_COLS)
        return 0;
    if (is_transpose(c->kernel) && c->rows != 1U)
        return 0;
    return c->expected <= pool && outputs(c) <= pool - c->expected;
}

/* One call behind the guards in mask. Returns RUN_OK or the guard it faulted at. */
static int run_once(const tail_case_t *c, unsigned mask)
{
    const uint32_t elem = ELEMENT[c->kernel];
    const uint32_t na = is_transpose(c->kernel) ? 0U : (uint32_t)c->rows * c->inner;
    const uint32_t nb = (uint32_t)c->inner * c->cols * width(c->kernel);
    uint8_t *const a = arena + A_END - na * elem;
    uint8_t *const b = arena + B_END - nb * elem;
    uint8_t *const s = arena + S_END - nb * elem;
    uint32_t state = 0x9E3779B9U ^ ((uint32_t)c->kernel << 24 | (uint32_t)c->rows << 16 | (uint32_t)c->inner << 8
                                    | c->cols);

    for (uint32_t i = 0; i < na; ++i)
        put(c->kernel, a, i, next(&state));
    for (uint32_t i = 0; i < nb; ++i)
        put(c->kernel, b, i, next(&state));
    memset(out_slot, CANARY, sizeof(out_slot));
    memset(arena + S_END - S_SLOT_BYTES, CANARY, S_SLOT_BYTES);
    last_status = ARM_MATH_TEST_FAILURE;

    if (setjmp(recover_env) != 0)
    {
        return faulting_guard();
    }
    if (mask)
    {
        armed = 1;
        protect(mask);
    }
    last_status = call(c, a, b, s, out_slot + CANARY_BYTES);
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
    if (elem == sizeof(h))
    {
        memcpy(&h, p + i * elem, sizeof(h));
        return h;
    }
    return p[i];
}

/* Returns 0 when the case could be judged. */
static int run_case(const tail_case_t *c, result_t *r)
{
    const uint32_t elem = ELEMENT[c->kernel], nb = (uint32_t)c->inner * c->cols * width(c->kernel);
    const uint32_t outs = outputs(c);
    const uint8_t *const scratch = arena + S_END - nb * elem;
    const uint8_t *const out = is_transpose(c->kernel) ? scratch : out_slot + CANARY_BYTES;
    unsigned mask = ALL_GUARDS;
    int rc;

    r->past = 0;
    r->wrong = 0;
    r->element = r->got = r->want = 0;
    for (;;)
    {
        rc = run_once(c, mask);
        armed = 0;
        ARM_MPU_Disable();
        if (rc >= GUARDS || (mask & (1U << rc)) == 0U)
            break;
        r->past |= 1U << rc;
        r->addr[rc] = fault_addr;
        r->pc[rc] = fault_pc;
        mask &= ~(1U << rc);
    }
    if (rc != RUN_OK)
        return 1;
    if (last_status != ARM_MATH_SUCCESS)
        r->wrong = 1;
    for (uint32_t i = 0; i < CANARY_BYTES; ++i)
    {
        r->wrong |= scratch[-1 - (int32_t)i] != CANARY;
        if (!is_transpose(c->kernel))
            r->wrong |= out_slot[i] != CANARY || out[outs * elem + i] != CANARY;
    }
    for (uint32_t i = 0; i < outs; ++i)
    {
        const uint32_t got = word_at(out, elem, i), want = TAIL_EXPECTED[c->expected + i];
        if (got != want)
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
    static unsigned total[KERNELS], past[KERNELS][GUARDS], wrong[KERNELS], unjudged[KERNELS];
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
                printf("FAIL: %s %ux%ux%u: faults outside the guards, address 0x%08lx, pc 0x%08lx\n",
                       KERNEL_NAME[c->kernel], c->rows, c->inner, c->cols, (unsigned long)fault_addr,
                       (unsigned long)fault_pc);
            failed++;
            continue;
        }
        for (unsigned g = 0; g < GUARDS; ++g)
        {
            if ((r.past & (1U << g)) && past[c->kernel][g]++ == 0U)
                printf("FAIL: %s %ux%ux%u: reads past %s, address 0x%08lx, pc 0x%08lx\n", KERNEL_NAME[c->kernel],
                       c->rows, c->inner, c->cols, matrix_name(c->kernel, g), (unsigned long)r.addr[g],
                       (unsigned long)r.pc[g]);
        }
        if (r.wrong && wrong[c->kernel]++ == 0U)
            printf("FAIL: %s %ux%ux%u: element %lu is 0x%lx, expected 0x%lx\n", KERNEL_NAME[c->kernel], c->rows,
                   c->inner, c->cols, (unsigned long)r.element, (unsigned long)r.got, (unsigned long)r.want);
        passed += r.past == 0U && !r.wrong;
        failed += r.past != 0U || r.wrong;
    }
    for (unsigned k = 0; k < KERNELS; ++k)
    {
        for (unsigned g = 0; g < GUARDS; ++g)
        {
            if (past[k][g])
                printf("FAIL: %s %u of %u cases read past %s\n", KERNEL_NAME[k], past[k][g], total[k],
                       matrix_name(k, g));
        }
        if (wrong[k])
            printf("FAIL: %s %u of %u cases give a wrong output or status\n", KERNEL_NAME[k], wrong[k], total[k]);
        if (unjudged[k])
            printf("FAIL: %s %u of %u cases fault outside the guards\n", KERNEL_NAME[k], unjudged[k], total[k]);
    }
    if (failed)
        return 1;
    printf("PASS: %u matrix-product tail cases (%s)\n", passed, TAIL_IMAGE);
    return 0;
}
