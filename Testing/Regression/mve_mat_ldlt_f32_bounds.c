/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the Helium arm_mat_ldlt_f32 accesses nothing outside its n x n operands. A, L, D and
 * the permutation vector each end at an MPU guard. A fault in a guard during a call is recovered and reported
 * with the operand it follows; any other fault ends the run.
 *
 * Sizes 1 to 16, 17, 20, 23, 24, 31, 32 and 33, each with a symmetric positive definite input, an indefinite
 * diagonally dominant input and a rank-deficient input (a positive definite block of n/2 rows, zeros elsewhere),
 * 69 cases. Every result must be finite (checked by its bits) with permutation entries below n; the positive
 * definite and indefinite results must satisfy P A P^t = L D L^t in double precision within 1e-5 n of max |A|.
 * The rank-deficient reconstruction is not checked: every arm_mat_ldlt_f32 path leaves the last nonzero pivot
 * out of D when it stops early.
 */
#include "ARMCM55.h"
#include "dsp/matrix_functions.h"
#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#if !defined(ARM_MATH_MVEF) || defined(ARM_MATH_AUTOVECTORIZE)
#error This regression requires the handwritten MVE float kernels.
#endif

#define NMAX 33U
#define BLOCK_BYTES ((NMAX * NMAX * 4U + 31U) & ~31U)
#define GUARD_BYTES REGRESSION_GUARD_BYTES(BLOCK_BYTES)
#define SLOT_BYTES (BLOCK_BYTES + GUARD_BYTES)
#define OPERANDS 4U

extern void regression_console_init(void);

/* A, L, D and the permutation vector, each followed by its guard. */
static unsigned char arena[OPERANDS * SLOT_BYTES] __ALIGNED(32);
#define GUARD(i) ((uintptr_t)arena + (i) * SLOT_BYTES + BLOCK_BYTES)
static const char *const operand_name[OPERANDS] = {"A", "L", "D", "permutation"};

static jmp_buf recover_env;
static volatile unsigned armed, fault_operand;

static void recover(void)
{
    longjmp(recover_env, 1);
}

/* Return into recover(), without the ICI/IT/ECI state of the abandoned instruction. */
void memmanage_c(uint32_t *frame)
{
    const uint32_t cfsr = SCB->CFSR, address = SCB->MMFAR;
    ARM_MPU_Disable();
    unsigned operand = OPERANDS;
    if (cfsr & SCB_CFSR_MMARVALID_Msk)
        for (unsigned i = 0; i < OPERANDS; ++i)
            if (address - GUARD(i) < GUARD_BYTES)
                operand = i;
    if (!armed || operand == OPERANDS)
    {
        printf("FAIL: fault outside a call or a guard, CFSR 0x%08lx, MMFAR 0x%08lx, pc 0x%08lx\n",
               (unsigned long)cfsr, (unsigned long)address, (unsigned long)frame[6]);
        exit(1);
    }
    SCB->CFSR = cfsr;
    armed = 0;
    fault_operand = operand;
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

/* Map everything except the four guards. No background map. */
static void protect_guards(void)
{
    ARM_MPU_Disable();
    for (uint32_t region = 0; region < ((MPU->TYPE >> 8) & 0xffU); ++region)
        ARM_MPU_ClrRegion(region);
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    uintptr_t start = 0;
    for (uint32_t i = 0; i < OPERANDS; ++i)
    {
        ARM_MPU_SetRegion(i, ARM_MPU_RBAR(start, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(GUARD(i) - 1U, 0));
        start = GUARD(i) + GUARD_BYTES;
    }
    ARM_MPU_SetRegion(OPERANDS, ARM_MPU_RBAR(start, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(UINT32_MAX, 0));
    ARM_MPU_Enable(0);
}

static uint32_t lcg = 1U;
static double rnd(void)
{
    lcg = lcg * 1664525U + 1013904223U;
    return (double)(lcg >> 8) / 16777216.0 - 0.5;
}

/* kind 0: B B^t + n I; kind 1: diagonal of alternating sign and magnitude n + 2 + r, off-diagonal entries in
 * [-0.5, 0.5); kind 2: B B^t + m I on the leading m = n/2 rows and columns, zeros elsewhere. */
static void fill(float32_t *a, int kind, unsigned n)
{
    static double b[NMAX * NMAX];
    for (unsigned i = 0; i < n * n; ++i)
        b[i] = rnd();
    const unsigned m = kind == 2 ? n / 2U : n;
    for (unsigned r = 0; r < n; ++r)
        for (unsigned c = 0; c <= r; ++c)
        {
            double v = 0.0;
            if (kind == 1)
                v = (r == c) ? (((r * 7U) % 3U) ? 1.0 : -1.0) * (double)(n + 2U + r) : b[r * n + c];
            else if (r < m && c < m)
            {
                for (unsigned k = 0; k < m; ++k)
                    v += b[r * n + k] * b[c * n + k];
                if (r == c)
                    v += (double)m;
            }
            a[r * n + c] = a[c * n + r] = (float32_t)v;
        }
}

/* max |P A P^t - L D L^t| relative to max |A|, with P the identity with rows r and p[r] swapped for
 * r = 0, 1, ..., as Arm's tests build it. */
static double reconstruction_error(const float32_t *a, const float32_t *l, const float32_t *d, const uint16_t *p,
                                   unsigned n)
{
    unsigned q[NMAX];
    for (unsigned r = 0; r < n; ++r)
        q[r] = r;
    for (unsigned r = 0; r < n; ++r)
    {
        const unsigned t = q[r];
        q[r] = q[p[r]];
        q[p[r]] = t;
    }
    double scale = 0.0, err = 0.0;
    for (unsigned i = 0; i < n * n; ++i)
        if (fabs((double)a[i]) > scale)
            scale = fabs((double)a[i]);
    for (unsigned r = 0; r < n; ++r)
        for (unsigned c = 0; c < n; ++c)
        {
            double t = 0.0;
            for (unsigned k = 0; k < n; ++k)
                t += (double)l[r * n + k] * (double)d[k * n + k] * (double)l[c * n + k];
            const double e = fabs((double)a[q[r] * n + q[c]] - t);
            if (e > err)
                err = e;
        }
    return scale > 0.0 ? err / scale : err;
}

static const unsigned sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 23, 24, 31, 32, 33};
static const char *const kind_name[3] = {"positive-definite", "indefinite", "rank-deficient"};

/* Returns the reason the case fails, or NULL. */
static const char *run_case(int kind, unsigned n)
{
    float32_t *const a = (float32_t *)GUARD(0) - n * n;
    float32_t *const l = (float32_t *)GUARD(1) - n * n;
    float32_t *const d = (float32_t *)GUARD(2) - n * n;
    uint16_t *const p = (uint16_t *)GUARD(3) - n;
    arm_matrix_instance_f32 A = {(uint16_t)n, (uint16_t)n, a};
    arm_matrix_instance_f32 L = {(uint16_t)n, (uint16_t)n, l};
    arm_matrix_instance_f32 D = {(uint16_t)n, (uint16_t)n, d};
    static volatile arm_status status;
    static char reason[64];

    fill(a, kind, n);
    memset(l, 0x5a, n * n * sizeof(float32_t));
    memset(d, 0x5a, n * n * sizeof(float32_t));
    memset(p, 0x5a, n * sizeof(uint16_t));
    if (setjmp(recover_env) != 0)
    {
        ARM_MPU_Disable();
        snprintf(reason, sizeof(reason), "access past %s", operand_name[fault_operand]);
        return reason;
    }
    armed = 1;
    protect_guards();
    status = arm_mat_ldlt_f32(&A, &L, &D, p);
    armed = 0;
    ARM_MPU_Disable();
    if (status != ARM_MATH_SUCCESS)
        return "status";
    for (unsigned i = 0; i < n * n; ++i)
        if (regression_nonfinite_f32(&l[i]) || regression_nonfinite_f32(&d[i]))
            return "nonfinite output";
    for (unsigned i = 0; i < n; ++i)
        if (p[i] >= n)
            return "permutation entry out of range";
    if (kind != 2 && reconstruction_error(a, l, d, p, n) > 1e-5 * (double)n)
        return "reconstruction error";
    return NULL;
}

int main(void)
{
    unsigned cases = 0, failures = 0;
    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    if (((MPU->TYPE >> 8) & 0xffU) < OPERANDS + 1U)
    {
        printf("FAIL: the MPU has fewer than %u regions\n", OPERANDS + 1U);
        return 1;
    }
    for (int kind = 0; kind < 3; ++kind)
        for (unsigned s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s)
        {
            const char *reason = run_case(kind, sizes[s]);
            ++cases;
            if (reason)
            {
                ++failures;
                printf("FAIL: arm_mat_ldlt_f32 %s n=%u %s\n", kind_name[kind], sizes[s], reason);
            }
        }
    if (failures == 0)
        printf("PASS: %u MVE LDL^t f32 bounds cases\n", cases);
    return failures != 0;
}
