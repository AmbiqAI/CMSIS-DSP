/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the SVM predictions weight every support vector
 * with its own dual coefficient and stay inside their arrays.
 *
 * arm_svm_linear_predict, arm_svm_polynomial_predict, arm_svm_rbf_predict and
 * arm_svm_sigmoid_predict, float32 and float16, run with the dual
 * coefficients, the support vectors and the input vector each ending at an
 * MPU-inaccessible guard, so a read past any of them faults. The Helium
 * polynomial, rbf and sigmoid kernels loaded a whole vector of dual
 * coefficients for their last blocks of support vectors and masked the sum,
 * and the sigmoid kernels did not advance past the coefficients of their
 * two-row block, so the last of 4n + 3 support vectors took the coefficient
 * of the vector two before it.
 *
 * The cases, their inputs as small integers and the expected classes come
 * from run_mve_svm_predict_exact.py, which chooses them so that the class
 * does not depend on the order of the sums or on the accuracy of exp and
 * tanh.
 *
 * A MemManage fault is recovered by rewriting the stacked return address. The
 * case is then counted as reading past that array and runs again without
 * that guard, whose memory holds NaN, so one run reports every array a kernel
 * reads past and the class it gives.
 */
#include "ARMCM55.h"
#include "dsp/svm_functions.h"
#include "dsp/svm_functions_f16.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
#define HELIUM_IMAGE 1
#else
#define HELIUM_IMAGE 0
#endif
#if HELIUM_IMAGE != SVM_EXPECT_HELIUM
#error The image does not select the paths the runner asked for.
#endif
#if defined(ARM_FLOAT16_SUPPORTED) != SVM_EXPECT_F16
#error The image does not have the float16 support the runner asked for.
#endif
#if HELIUM_IMAGE && !defined(ARM_MATH_MVE_FLOAT16)
#error The Helium image does not select the Helium float16 kernels.
#endif

enum { K_LINEAR, K_POLYNOMIAL, K_RBF, K_SIGMOID, KINDS };
enum { T_F32, T_F16, TYPES };
enum { G_DUAL, G_SV, G_IN, GUARDS };

typedef struct {
    uint32_t offset; /* in SVM_POOL: gamma, coef0, degree, the input, the dual coefficients, the support vectors */
    uint8_t kind, count, dim;
} svm_set_t;

typedef struct {
    uint16_t set;
    int16_t intercept2; /* twice the intercept */
    int8_t hot;         /* the support vector that alone has a coefficient, or -1 */
    int8_t coef;        /* that coefficient */
    uint8_t expected;   /* index of the class */
} svm_case_t;

#include "svm_predict_exact_cases.h"

extern void regression_console_init(void);

#define GRANULE 32U
#define ROUND_UP(bytes) (((bytes) + GRANULE - 1U) & ~(GRANULE - 1U))
#define CANARY 0x5A5A5A5A
#define NAN_FILL 0xFFU /* 0xFFFFFFFF and 0xFFFF are NaN */
#define DUAL_SLOT_BYTES ROUND_UP(SVM_MAX_COUNT * sizeof(float32_t))
#define SV_SLOT_BYTES ROUND_UP(SVM_MAX_COUNT * SVM_MAX_DIM * sizeof(float32_t))
#define IN_SLOT_BYTES ROUND_UP(SVM_MAX_DIM * sizeof(float32_t))
#define GUARD_BYTES REGRESSION_GUARD_BYTES(SV_SLOT_BYTES)
#define DUAL_END (DUAL_SLOT_BYTES)
#define SV_END (DUAL_END + GUARD_BYTES + SV_SLOT_BYTES)
#define IN_END (SV_END + GUARD_BYTES + IN_SLOT_BYTES)
#define ARENA_BYTES (IN_END + GUARD_BYTES)
#define ALL_GUARDS ((1U << GUARDS) - 1U)
#define FPSCR_LTPSIZE_MASK (7UL << 16)
#define FPSCR_LTPSIZE_NONE (4UL << 16)

_Static_assert(GUARD_BYTES % GRANULE == 0U, "the guards must start on an MPU granule");
_Static_assert(SV_SLOT_BYTES >= DUAL_SLOT_BYTES && SV_SLOT_BYTES >= IN_SLOT_BYTES,
               "the guards are sized for the largest array");

enum { RUN_OK = GUARDS, RUN_OTHER };

typedef struct {
    unsigned past;                     /* bit g: the run faulted at guard g */
    uint32_t addr[GUARDS], pc[GUARDS]; /* of that fault */
    int wrong;                         /* the class or a canary is wrong */
    int32_t got;
} result_t;

static const uint32_t GUARD_START[GUARDS] = {DUAL_END, SV_END, IN_END};
static const char *const ARRAY_NAME[GUARDS] = {"pDualCoef", "supportVectors", "in"};
static const char *const KERNEL_NAME[TYPES][KINDS] = {
    {"arm_svm_linear_predict_f32", "arm_svm_polynomial_predict_f32", "arm_svm_rbf_predict_f32",
     "arm_svm_sigmoid_predict_f32"},
    {"arm_svm_linear_predict_f16", "arm_svm_polynomial_predict_f16", "arm_svm_rbf_predict_f16",
     "arm_svm_sigmoid_predict_f16"}};
static const int32_t CLASS_IDS[2] = {SVM_CLASS_0, SVM_CLASS_1};

/* [dual coefficients | guard | support vectors | guard | input | guard]: each array ends where its guard
 * starts. */
static uint8_t arena[ARENA_BYTES] __ALIGNED(32);
static int32_t result_slot[3];
static jmp_buf recover_env;
static volatile uint32_t fault_addr, fault_addr_valid, fault_pc, armed;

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

/* Any other fault ends the run: the model would spin in the default handler
 * until the runner's timeout. */
void HardFault_Handler(void)
{
    ARM_MPU_Disable();
    printf("FAIL: HardFault, CFSR 0x%08lx, HFSR 0x%08lx\n", (unsigned long)SCB->CFSR, (unsigned long)SCB->HFSR);
    exit(1);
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

static int case_valid(const svm_case_t *c)
{
    const uint32_t pool = sizeof(SVM_POOL) / sizeof(SVM_POOL[0]);
    const svm_set_t *s;
    uint32_t need;
    if (c->set >= SVM_SET_COUNT || c->expected > 1U)
        return 0;
    s = &SVM_SETS[c->set];
    if (s->kind >= KINDS || s->count > SVM_MAX_COUNT || s->dim < 1U || s->dim > SVM_MAX_DIM)
        return 0;
    if (c->hot < -1 || c->hot >= (int)s->count)
        return 0;
    need = 3U + s->dim + s->count + (uint32_t)s->count * s->dim;
    return s->offset <= pool && need <= pool - s->offset;
}

/* The dual coefficient of support vector row in a case. */
static int32_t coefficient(const svm_case_t *c, const int8_t *dual, uint32_t row)
{
    if (c->hot < 0)
        return dual[row];
    return row == (uint32_t)c->hot ? c->coef : 0;
}

/* One prediction of a type with the arrays at their guards: fills them from the set, initialises the instance
 * and calls the kernel behind the guards in mask. */
#define DEFINE_PREDICT(T, FLOAT)                                                                             \
    static void fill_##T(const svm_case_t *c, FLOAT *dual, FLOAT *sv, FLOAT *in)                             \
    {                                                                                                        \
        const svm_set_t *s = &SVM_SETS[c->set];                                                              \
        const int8_t *p = &SVM_POOL[s->offset + 3U];                                                         \
        for (uint32_t j = 0; j < s->dim; ++j)                                                                \
            in[j] = (FLOAT)p[j];                                                                             \
        for (uint32_t i = 0; i < s->count; ++i)                                                              \
            dual[i] = (FLOAT)coefficient(c, p + s->dim, i);                                                  \
        for (uint32_t i = 0; i < (uint32_t)s->count * s->dim; ++i)                                           \
            sv[i] = (FLOAT)p[s->dim + s->count + i];                                                         \
    }                                                                                                        \
    static void predict_##T(const svm_case_t *c, const FLOAT *dual, const FLOAT *sv, const FLOAT *in,        \
                            unsigned mask, int32_t *result)                                                  \
    {                                                                                                        \
        const svm_set_t *s = &SVM_SETS[c->set];                                                              \
        const int8_t *p = &SVM_POOL[s->offset];                                                              \
        const FLOAT intercept = (FLOAT)(0.5f * (float32_t)c->intercept2);                                    \
        const FLOAT gamma = (FLOAT)p[0], coef0 = (FLOAT)p[1];                                                \
        arm_svm_linear_instance_##T linear;                                                                  \
        arm_svm_polynomial_instance_##T polynomial;                                                          \
        arm_svm_rbf_instance_##T rbf;                                                                        \
        arm_svm_sigmoid_instance_##T sigmoid;                                                                \
        arm_svm_linear_init_##T(&linear, s->count, s->dim, intercept, dual, sv, CLASS_IDS);                  \
        arm_svm_polynomial_init_##T(&polynomial, s->count, s->dim, intercept, dual, sv, CLASS_IDS, p[2],     \
                                    coef0, gamma);                                                           \
        arm_svm_rbf_init_##T(&rbf, s->count, s->dim, intercept, dual, sv, CLASS_IDS, gamma);                 \
        arm_svm_sigmoid_init_##T(&sigmoid, s->count, s->dim, intercept, dual, sv, CLASS_IDS, coef0, gamma);  \
        if (mask)                                                                                            \
        {                                                                                                    \
            armed = 1;                                                                                       \
            protect(mask);                                                                                   \
        }                                                                                                    \
        switch (s->kind)                                                                                     \
        {                                                                                                    \
        case K_LINEAR:                                                                                       \
            arm_svm_linear_predict_##T(&linear, in, result);                                                 \
            break;                                                                                           \
        case K_POLYNOMIAL:                                                                                   \
            arm_svm_polynomial_predict_##T(&polynomial, in, result);                                         \
            break;                                                                                           \
        case K_RBF:                                                                                          \
            arm_svm_rbf_predict_##T(&rbf, in, result);                                                       \
            break;                                                                                           \
        default:                                                                                             \
            arm_svm_sigmoid_predict_##T(&sigmoid, in, result);                                               \
            break;                                                                                           \
        }                                                                                                    \
        armed = 0;                                                                                           \
        ARM_MPU_Disable();                                                                                   \
    }

DEFINE_PREDICT(f32, float32_t)
#if defined(ARM_FLOAT16_SUPPORTED)
DEFINE_PREDICT(f16, float16_t)
#endif

/* One call behind the guards in mask. Returns RUN_OK or the guard it faulted at. */
static int run_once(const svm_case_t *c, unsigned type, unsigned mask)
{
    const svm_set_t *s = &SVM_SETS[c->set];
    const uint32_t elem = type == T_F16 ? sizeof(uint16_t) : sizeof(float32_t);
    void *const dual = arena + DUAL_END - s->count * elem;
    void *const sv = arena + SV_END - (uint32_t)s->count * s->dim * elem;
    void *const in = arena + IN_END - s->dim * elem;

    memset(arena, NAN_FILL, sizeof(arena));
    result_slot[0] = result_slot[2] = CANARY;
    result_slot[1] = -1;
    if (type == T_F32)
        fill_f32(c, dual, sv, in);
#if defined(ARM_FLOAT16_SUPPORTED)
    else
        fill_f16(c, dual, sv, in);
#endif
    if (setjmp(recover_env) != 0)
    {
        return faulting_guard();
    }
    if (type == T_F32)
        predict_f32(c, dual, sv, in, mask, &result_slot[1]);
#if defined(ARM_FLOAT16_SUPPORTED)
    else
        predict_f16(c, dual, sv, in, mask, &result_slot[1]);
#endif
    return RUN_OK;
}

/* Returns 0 when the case could be judged. */
static int run_case(const svm_case_t *c, unsigned type, result_t *r)
{
    unsigned mask = ALL_GUARDS;
    int rc;

    r->past = 0;
    for (;;)
    {
        rc = run_once(c, type, mask);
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
    r->got = result_slot[1];
    r->wrong = r->got != CLASS_IDS[c->expected] || result_slot[0] != CANARY || result_slot[2] != CANARY;
    return 0;
}

static void describe(const svm_case_t *c, unsigned type)
{
    const svm_set_t *s = &SVM_SETS[c->set];
    printf("FAIL: %s %u vectors of %u, ", KERNEL_NAME[type][s->kind], s->count, s->dim);
    if (c->hot < 0)
        printf("dense");
    else
        printf("coefficient %d alone", c->hot);
    printf(", intercept %d/2: ", c->intercept2);
}

int main(void)
{
    static unsigned total[TYPES][KINDS], past[TYPES][KINDS][GUARDS], wrong[TYPES][KINDS], unjudged[TYPES][KINDS];
    unsigned passed = 0, failed = 0;

    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    if (!guards_work())
        return 1;
    for (unsigned type = 0; type < (SVM_EXPECT_F16 ? TYPES : 1U); ++type)
    {
        for (unsigned i = 0; i < SVM_CASE_COUNT; ++i)
        {
            const svm_case_t *c = &SVM_CASES[i];
            unsigned kind;
            result_t r;
            if (!case_valid(c))
            {
                printf("FAIL: case %u is invalid\n", i);
                return 1;
            }
            kind = SVM_SETS[c->set].kind;
            total[type][kind]++;
            if (run_case(c, type, &r))
            {
                if (unjudged[type][kind]++ == 0U)
                {
                    describe(c, type);
                    printf("faults outside the guards, address 0x%08lx, pc 0x%08lx\n", (unsigned long)fault_addr,
                           (unsigned long)fault_pc);
                }
                failed++;
                continue;
            }
            for (unsigned g = 0; g < GUARDS; ++g)
            {
                if ((r.past & (1U << g)) && past[type][kind][g]++ == 0U)
                {
                    describe(c, type);
                    printf("reads past %s, address 0x%08lx, pc 0x%08lx\n", ARRAY_NAME[g], (unsigned long)r.addr[g],
                           (unsigned long)r.pc[g]);
                }
            }
            if (r.wrong && wrong[type][kind]++ == 0U)
            {
                describe(c, type);
                printf("class %ld, expected %ld\n", (long)r.got, (long)CLASS_IDS[c->expected]);
            }
            passed += r.past == 0U && !r.wrong;
            failed += r.past != 0U || r.wrong;
        }
    }
    for (unsigned type = 0; type < TYPES; ++type)
    {
        for (unsigned k = 0; k < KINDS; ++k)
        {
            for (unsigned g = 0; g < GUARDS; ++g)
            {
                if (past[type][k][g])
                    printf("FAIL: %s %u of %u cases read past %s\n", KERNEL_NAME[type][k], past[type][k][g],
                           total[type][k], ARRAY_NAME[g]);
            }
            if (wrong[type][k])
                printf("FAIL: %s %u of %u cases give a wrong class\n", KERNEL_NAME[type][k], wrong[type][k],
                       total[type][k]);
            if (unjudged[type][k])
                printf("FAIL: %s %u of %u cases fault outside the guards\n", KERNEL_NAME[type][k],
                       unjudged[type][k], total[type][k]);
        }
    }
    if (failed)
        return 1;
    printf("PASS: %u SVM prediction cases (%s)\n", passed, SVM_IMAGE);
    return 0;
}
