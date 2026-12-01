/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: arm_spline_f32, the six algorithms of arm_sort_f32
 * and arm_merge_sort_f32 touch only their documented buffers and return, at
 * every blockSize from 0.
 *
 * Every buffer of a call lies in a block of its own between two
 * MPU-inaccessible guards. Each case runs twice: with the buffers ending at
 * their upper guards, then starting at their lower guards, so an access
 * before or after any of them faults. The rest of each block must keep its
 * canary bytes and the inputs their values. A SysTick deadline ends a call
 * that does not return.
 *
 * The cases and their exact expected outputs come from
 * run_spline_sort_bounds.py. A sort case flagged as a permutation (the
 * bitonic sort outside ascending powers of two) is compared after sorting
 * its output here. A fault or a missed deadline ends the run; a wrong result
 * is reported once per kernel and the run continues.
 */
#include "ARMCM55.h"
#include "dsp/interpolation_functions.h"
#include "dsp/support_functions.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

typedef struct {
    uint8_t alg; /* arm_sort_alg, or 6 for arm_merge_sort_f32 */
    uint8_t dir, inplace;
    uint8_t mode; /* 0: the output is the sorted input, 1: a permutation of it */
    uint8_t n;
    uint16_t x; /* inputs in SSB_BITS */
    uint32_t e; /* expected outputs (ascending for a permutation) */
} ssb_sort_case_t;

typedef struct {
    uint8_t kind; /* 0: coefficients given, 1: natural init, 2: parabolic runout init */
    uint8_t n;
    uint32_t x, y, coeffs;
} ssb_instance_t;

typedef struct {
    uint8_t instance, layout, n;
    uint32_t q, e;
} ssb_spline_case_t;

#include "spline_sort_cases.h"

extern void regression_console_init(void);

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))
#define BLOCKS 5U
#define BLOCK_BYTES 256U
#define GUARD_BYTES REGRESSION_GUARD_BYTES(BLOCK_BYTES)
#define STRIDE (GUARD_BYTES + BLOCK_BYTES)
#define GUARD_ADDR(j) ((uintptr_t)arena + (j) * STRIDE)
#define BLOCK_ADDR(k) (GUARD_ADDR(k) + GUARD_BYTES)
#define CANARY 0xA5
#define MERGE 6U
#define SPLINE 7U
#define SPLINE_INIT 8U
#define KERNELS 9U
#define PERIOD 0x01000000UL /* SysTick cycles */
#define CALL_PERIODS 1U
#define LARGE_PERIODS 64U
#define LARGE_MAX 65536U

static const char *const NAMES[KERNELS] = {
    "arm_bitonic_sort_f32", "arm_bubble_sort_f32", "arm_heap_sort_f32", "arm_insertion_sort_f32", "arm_quick_sort_f32",
    "arm_selection_sort_f32", "arm_merge_sort_f32", "arm_spline_f32", "arm_spline_init_f32"};

typedef struct {
    const char *name; /* NULL: the block holds no buffer */
    unsigned char *start;
    uint32_t bytes;
    uint8_t writable;
} buffer_t;

/* guard 0, block 0, guard 1, ... block BLOCKS - 1, guard BLOCKS */
static unsigned char arena[BLOCKS * STRIDE + GUARD_BYTES] __ALIGNED(32);
static unsigned char snapshot[BLOCKS][BLOCK_BYTES];
static buffer_t buffers[BLOCKS];
static float32_t large[LARGE_MAX];

static uint8_t at_end; /* the buffers of this case end at their upper guards */
static unsigned kernel = SPLINE;
static char what[96] = "startup";
static volatile uint32_t periods_left;
static uint32_t periods_given;

static void stop_checks(void)
{
    ARM_MPU_Disable();
    SysTick->CTRL = 0U;
}

void MemManage_Handler(void)
{
    const uint32_t status = SCB->CFSR;
    const uintptr_t address = SCB->MMFAR;
    const uintptr_t offset = address - (uintptr_t)arena;
    const uint32_t guard = (uint32_t)(offset / STRIDE);

    stop_checks();
    if ((status & SCB_CFSR_MMARVALID_Msk) == 0U || address < (uintptr_t)arena || offset >= sizeof(arena)
        || offset % STRIDE >= GUARD_BYTES) {
        printf("FAIL: %s %s: MemManage fault, CFSR 0x%08lx MMFAR 0x%08lx\n", NAMES[kernel], what,
               (unsigned long)status, (unsigned long)address);
    } else if (at_end && guard >= 1U && buffers[guard - 1U].name != NULL) {
        printf("FAIL: %s %s: access %lu bytes past the end of %s\n", NAMES[kernel], what,
               (unsigned long)(address - GUARD_ADDR(guard)), buffers[guard - 1U].name);
    } else if (!at_end && guard < BLOCKS && buffers[guard].name != NULL) {
        printf("FAIL: %s %s: access %lu bytes before the start of %s\n", NAMES[kernel], what,
               (unsigned long)(BLOCK_ADDR(guard) - address), buffers[guard].name);
    } else {
        printf("FAIL: %s %s: access at 0x%08lx, next to no buffer\n", NAMES[kernel], what, (unsigned long)address);
    }
    exit(1);
}

void HardFault_Handler(void)
{
    const uint32_t status = SCB->CFSR, hard = SCB->HFSR;

    stop_checks();
    printf("FAIL: %s %s: HardFault, CFSR 0x%08lx HFSR 0x%08lx\n", NAMES[kernel], what, (unsigned long)status,
           (unsigned long)hard);
    exit(1);
}

void SysTick_Handler(void)
{
    if (periods_left != 0U && --periods_left == 0U) {
        stop_checks();
        printf("FAIL: %s %s: did not return in %lu x 2^24 SysTick cycles\n", NAMES[kernel], what,
               (unsigned long)periods_given);
        exit(1);
    }
}

/* Maps everything except the guards; there is no background map. */
static int guards_setup(void)
{
    const uint32_t regions = (MPU->TYPE & MPU_TYPE_DREGION_Msk) >> MPU_TYPE_DREGION_Pos;

    if (regions < BLOCKS + 2U) {
        return 0;
    }
    ARM_MPU_Disable();
    for (uint32_t region = 0; region < regions; ++region) {
        ARM_MPU_ClrRegion(region);
    }
    ARM_MPU_SetMemAttr(0, ARM_MPU_ATTR(ARM_MPU_ATTR_NON_CACHEABLE, ARM_MPU_ATTR_NON_CACHEABLE));
    for (uint32_t region = 0; region <= BLOCKS + 1U; ++region) {
        const uint32_t base = (region == 0U) ? 0U : (uint32_t)(GUARD_ADDR(region - 1U) + GUARD_BYTES);
        const uint32_t limit = (region == BLOCKS + 1U) ? UINT32_MAX : (uint32_t)(GUARD_ADDR(region) - 1U);
        ARM_MPU_SetRegion(region, ARM_MPU_RBAR(base, ARM_MPU_SH_NON, 0, 1, 0), ARM_MPU_RLAR(limit, 0));
    }
    return 1;
}

static void call_begin(unsigned k, uint32_t periods)
{
    kernel = k;
    periods_given = periods;
    periods_left = periods;
    SysTick->LOAD = PERIOD - 1U;
    SysTick->VAL = 0U;
    SysTick->CTRL = SysTick_CTRL_CLKSOURCE_Msk | SysTick_CTRL_TICKINT_Msk | SysTick_CTRL_ENABLE_Msk;
    ARM_MPU_Enable(0);
}

static void call_end(void)
{
    stop_checks();
    periods_left = 0U;
}

static void begin_case(uint8_t end)
{
    at_end = end;
    memset(arena, CANARY, sizeof(arena));
    memset(buffers, 0, sizeof(buffers));
}

/* A buffer of count floats in block k, against the guard this case uses. NULL when it does not fit. */
static float32_t *claim(uint32_t k, const char *name, uint32_t count, uint8_t writable)
{
    const uint32_t bytes = count * (uint32_t)sizeof(float32_t);

    if (k >= BLOCKS || count > BLOCK_BYTES / sizeof(float32_t)) {
        return NULL;
    }
    buffers[k].name = name;
    buffers[k].bytes = bytes;
    buffers[k].writable = writable;
    buffers[k].start = (unsigned char *)(at_end ? BLOCK_ADDR(k) + BLOCK_BYTES - bytes : BLOCK_ADDR(k));
    return (float32_t *)(void *)buffers[k].start;
}

static void load(float32_t *dst, uint32_t offset, uint32_t count)
{
    memcpy(dst, &SSB_BITS[offset], count * sizeof(float32_t));
}

static int in_table(uint32_t offset, uint32_t count)
{
    return offset <= COUNT(SSB_BITS) && count <= COUNT(SSB_BITS) - offset;
}

static void take_snapshot(void)
{
    for (uint32_t k = 0; k < BLOCKS; k++) {
        memcpy(snapshot[k], (const void *)BLOCK_ADDR(k), BLOCK_BYTES);
    }
}

/* Every byte outside the writable buffers still has its value from the snapshot. */
static int blocks_unchanged(void)
{
    for (uint32_t k = 0; k < BLOCKS; k++) {
        const unsigned char *block = (const unsigned char *)BLOCK_ADDR(k);
        uint32_t skip_from = BLOCK_BYTES, skip_to = BLOCK_BYTES;

        if (buffers[k].name != NULL && buffers[k].writable) {
            skip_from = (uint32_t)(buffers[k].start - block);
            skip_to = skip_from + buffers[k].bytes;
        }
        if (memcmp(block, snapshot[k], skip_from) != 0
            || memcmp(block + skip_to, snapshot[k] + skip_to, BLOCK_BYTES - skip_to) != 0) {
            return 0;
        }
    }
    return 1;
}

static uint32_t bits_of(const float32_t *p)
{
    uint32_t bits;
    memcpy(&bits, p, sizeof(bits));
    return bits;
}

/* The index of the first output that differs from SSB_BITS[e + i], or -1. */
static int first_mismatch(const float32_t *out, uint32_t e, uint32_t count)
{
    for (uint32_t i = 0; i < count; i++) {
        if (bits_of(&out[i]) != SSB_BITS[e + i]) {
            return (int)i;
        }
    }
    return -1;
}

enum { CASE_OK = 0, CASE_INVALID, CASE_STRAY, CASE_VALUE, CASE_INSTANCE };
static int bad_index;
static uint32_t bad_got, bad_expected;

static int value_failure(const float32_t *out, uint32_t e, int index)
{
    bad_index = index;
    bad_got = bits_of(&out[index]);
    bad_expected = SSB_BITS[e + (uint32_t)index];
    return CASE_VALUE;
}

static int sort_case(const ssb_sort_case_t *t, uint8_t end)
{
    const uint32_t n = t->n;
    float32_t sorted[BLOCK_BYTES / sizeof(float32_t)];
    float32_t *src, *dst, *work = NULL;
    const float32_t *checked;
    int bad;

    snprintf(what, sizeof(what), "blockSize=%lu dir=%u %s %s", (unsigned long)n, t->dir,
             t->inplace ? "in-place" : "out-of-place", end ? "end-guarded" : "start-guarded");
    kernel = t->alg <= MERGE ? t->alg : MERGE;
    if (t->alg > MERGE || t->dir > 1U || t->mode > 1U || !in_table(t->x, n) || !in_table(t->e, n)) {
        return CASE_INVALID;
    }
    begin_case(end);
    /* arm_merge_sort_f32 documents pSrc as in,out; arm_sort_f32 documents it as in. */
    src = claim(0, "pSrc", n, (uint8_t)(t->inplace || t->alg == MERGE));
    dst = t->inplace ? src : claim(1, "pDst", n, 1);
    if (t->alg == MERGE) {
        work = claim(2, "buffer", n, 1);
    }
    if (src == NULL || dst == NULL || (t->alg == MERGE && work == NULL)) {
        return CASE_INVALID;
    }
    load(src, t->x, n);
    take_snapshot();
    if (t->alg == MERGE) {
        arm_merge_sort_instance_f32 S;
        arm_merge_sort_init_f32(&S, (arm_sort_dir)t->dir, work);
        call_begin(MERGE, CALL_PERIODS);
        arm_merge_sort_f32(&S, src, dst, n);
        call_end();
    } else {
        arm_sort_instance_f32 S;
        arm_sort_init_f32(&S, (arm_sort_alg)t->alg, (arm_sort_dir)t->dir);
        call_begin(t->alg, CALL_PERIODS);
        arm_sort_f32(&S, src, dst, n);
        call_end();
    }
    if (!blocks_unchanged()) {
        return CASE_STRAY;
    }
    checked = dst;
    if (t->mode == 1U) {
        memcpy(sorted, dst, n * sizeof(float32_t));
        for (uint32_t i = 1; i < n; i++) {
            const float32_t v = sorted[i];
            uint32_t j = i;
            for (; j > 0U && sorted[j - 1U] > v; j--) {
                sorted[j] = sorted[j - 1U];
            }
            sorted[j] = v;
        }
        checked = sorted;
    }
    bad = first_mismatch(checked, t->e, n);
    return bad < 0 ? CASE_OK : value_failure(checked, t->e, bad);
}

/* In place, on a permutation of 0..n-1; these sizes need no guard, only the deadline. */
static int bitonic_large_case(uint32_t n)
{
    arm_sort_instance_f32 S;

    snprintf(what, sizeof(what), "blockSize=%lu dir=1 in-place", (unsigned long)n);
    kernel = 0U;
    if (n == 0U || n > LARGE_MAX || (n & (n - 1U)) != 0U) {
        return CASE_INVALID;
    }
    begin_case(1);
    for (uint32_t i = 0; i < n; i++) {
        large[i] = (float32_t)((i * SSB_BITONIC_MULTIPLIER) % n);
    }
    arm_sort_init_f32(&S, ARM_SORT_BITONIC, ARM_SORT_ASCENDING);
    call_begin(0U, LARGE_PERIODS);
    arm_sort_f32(&S, large, large, n);
    call_end();
    for (uint32_t i = 0; i < n; i++) {
        const float32_t expected = (float32_t)i;
        if (bits_of(&large[i]) != bits_of(&expected)) {
            bad_index = (int)i;
            bad_got = bits_of(&large[i]);
            bad_expected = bits_of(&expected);
            return CASE_VALUE;
        }
    }
    return CASE_OK;
}

static int same_instance(const arm_spline_instance_f32 *a, const arm_spline_instance_f32 *b)
{
    return a->x == b->x && a->y == b->y && a->n_x == b->n_x && a->coeffs == b->coeffs;
}

static int spline_case(const ssb_spline_case_t *t, uint8_t end)
{
    const ssb_instance_t *in;
    arm_spline_instance_f32 S, kept;
    float32_t *xq, *out, *x, *y, *coeffs;
    uint32_t n, ncoeffs;
    const uint32_t bs = t->n;

    kernel = SPLINE;
    snprintf(what, sizeof(what), "case with an instance out of range");
    if (t->instance >= COUNT(SSB_INSTANCES) || t->layout >= COUNT(SSB_LAYOUTS)) {
        return CASE_INVALID;
    }
    in = &SSB_INSTANCES[t->instance];
    n = in->n;
    ncoeffs = 3U * (n - 1U);
    snprintf(what, sizeof(what), "n=%lu %s %s blockSize=%lu %s", (unsigned long)n,
             in->kind == 0U ? "direct" : in->kind == 1U ? "natural" : "parabolic", SSB_LAYOUTS[t->layout],
             (unsigned long)bs, end ? "end-guarded" : "start-guarded");
    if (n < 2U || in->kind > 2U || !in_table(in->x, n) || !in_table(in->y, n) || !in_table(in->coeffs, ncoeffs)
        || !in_table(t->q, bs) || !in_table(t->e, bs)) {
        return CASE_INVALID;
    }
    begin_case(end);
    xq = claim(0, "xq", bs, 0);
    x = claim(2, "x", n, 0);
    y = claim(3, "y", n, 0);
    coeffs = claim(4, "coeffs", ncoeffs, (uint8_t)(in->kind != 0U));
    if (xq == NULL || x == NULL || y == NULL || coeffs == NULL) {
        return CASE_INVALID;
    }
    load(xq, t->q, bs);
    load(x, in->x, n);
    load(y, in->y, n);
    if (in->kind == 0U) {
        load(coeffs, in->coeffs, ncoeffs);
        S.type = ARM_SPLINE_NATURAL;
        S.x = x;
        S.y = y;
        S.n_x = n;
        S.coeffs = coeffs;
    } else {
        float32_t *temp = claim(1, "tempBuffer", 2U * n - 1U, 1);
        if (temp == NULL) {
            return CASE_INVALID;
        }
        take_snapshot();
        call_begin(SPLINE_INIT, CALL_PERIODS);
        arm_spline_init_f32(&S, in->kind == 1U ? ARM_SPLINE_NATURAL : ARM_SPLINE_PARABOLIC_RUNOUT, x, y, n, coeffs, temp);
        call_end();
        if (!blocks_unchanged()) {
            return CASE_STRAY;
        }
        if (S.x != x || S.y != y || S.n_x != n || S.coeffs != coeffs) {
            return CASE_INSTANCE;
        }
        /* b is the slope; c and d are zero, of either sign. */
        for (uint32_t i = 0; i < ncoeffs; i++) {
            const uint32_t got = bits_of(&coeffs[i]), expected = SSB_BITS[in->coeffs + i];
            if (expected == 0U ? (got & 0x7FFFFFFFU) != 0U : got != expected) {
                return value_failure(coeffs, in->coeffs, (int)i);
            }
        }
        memset((void *)BLOCK_ADDR(1), CANARY, BLOCK_BYTES);
        buffers[4].writable = 0;
        kernel = SPLINE;
    }
    out = claim(1, "pDst", bs, 1);
    if (out == NULL) {
        return CASE_INVALID;
    }
    take_snapshot();
    kept = S;
    /* Two calls on one instance, each followed by a zero-length call at the end of the buffers. */
    for (unsigned pass = 0; pass < 2U; pass++) {
        int bad;

        call_begin(SPLINE, CALL_PERIODS);
        arm_spline_f32(&S, xq, out, bs);
        call_end();
        if (!blocks_unchanged()) {
            return CASE_STRAY;
        }
        if (!same_instance(&S, &kept)) {
            return CASE_INSTANCE;
        }
        bad = first_mismatch(out, t->e, bs);
        if (bad >= 0) {
            return value_failure(out, t->e, bad);
        }
        memset(out, CANARY, bs * sizeof(float32_t));
        buffers[1].writable = 0;
        call_begin(SPLINE, CALL_PERIODS);
        arm_spline_f32(&S, xq + bs, out + bs, 0U);
        call_end();
        if (!blocks_unchanged()) {
            return CASE_STRAY;
        }
        buffers[1].writable = 1;
        if (!same_instance(&S, &kept)) {
            return CASE_INSTANCE;
        }
    }
    return CASE_OK;
}

static unsigned failed[KERNELS], total[KERNELS];
static unsigned spline_passed, sort_passed;

static void record(int result, unsigned *passed)
{
    /* arm_spline_init_f32 runs inside a spline case: count the case under the kernel that failed. */
    total[kernel]++;
    if (result == CASE_OK) {
        (*passed)++;
        return;
    }
    if (failed[kernel]++ != 0U) {
        return;
    }
    if (result == CASE_INVALID) {
        printf("FAIL: %s %s: invalid case\n", NAMES[kernel], what);
    } else if (result == CASE_STRAY) {
        printf("FAIL: %s %s: changed memory outside its output\n", NAMES[kernel], what);
    } else if (result == CASE_INSTANCE) {
        printf("FAIL: %s %s: wrong instance fields\n", NAMES[kernel], what);
    } else {
        printf("FAIL: %s %s: output %d got 0x%08lx expected 0x%08lx\n", NAMES[kernel], what, bad_index,
               (unsigned long)bad_got, (unsigned long)bad_expected);
    }
}

int main(void)
{
    unsigned failed_kernels = 0;

    regression_console_init();
    if (!guards_setup()) {
        printf("FAIL: the MPU has fewer than %u regions\n", (unsigned)(BLOCKS + 2U));
        return 1;
    }
    for (unsigned i = 0; i < COUNT(SSB_SPLINES); i++) {
        record(spline_case(&SSB_SPLINES[i], 1), &spline_passed);
        record(spline_case(&SSB_SPLINES[i], 0), &spline_passed);
    }
    for (unsigned i = 0; i < COUNT(SSB_SORTS); i++) {
        record(sort_case(&SSB_SORTS[i], 1), &sort_passed);
        record(sort_case(&SSB_SORTS[i], 0), &sort_passed);
    }
    for (unsigned i = 0; i < COUNT(SSB_BITONIC_LARGE); i++) {
        record(bitonic_large_case(SSB_BITONIC_LARGE[i]), &sort_passed);
    }
    for (unsigned k = 0; k < KERNELS; k++) {
        if (failed[k] != 0U) {
            printf("FAIL: %s %u of %u cases\n", NAMES[k], failed[k], total[k]);
            failed_kernels++;
        }
    }
    if (failed_kernels != 0U) {
        printf("FAIL: %u of %u kernels\n", failed_kernels, (unsigned)KERNELS);
        return 1;
    }
    printf("PASS: %u spline and %u sort bounds cases (%s)\n", spline_passed, sort_passed, SSB_IMAGE);
    return 0;
}
