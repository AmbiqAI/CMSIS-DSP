/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the fixed-point real FFT stays inside its input.
 *
 * arm_rfft_q31 and arm_rfft_q15 take fftLen elements (the inverse transform
 * fftLen + 2, as arm_rifft_input_buffer_size gives) and write the length of
 * arm_rfft_output_buffer_size (the inverse transform fftLen). pSrc and pDst
 * each end at an MPU-inaccessible guard and, where they start on a 32-byte
 * MPU granule, start right after another; otherwise canary bytes fill the
 * granule below them. The Helium forward transform read two elements past
 * pSrc: its split stage loaded whole vectors from pSrc[2] on, and the last
 * one holds a single bin.
 *
 * Each transform must give, bit for bit, what the same call gives on buffers
 * with room around them, and leave the same values in pSrc (the forward
 * transform keeps its complex transform there). The Helium image also calls
 * the split stages arm_split_rfft_q31/_q15 and arm_split_rifft_q31/_q15 on
 * their own, against outputs that run_mve_rfft_input_bound.py computes in
 * integers.
 *
 * A MemManage fault is recovered by rewriting the stacked return address. A
 * case that faults past pSrc runs again with four more bytes of room between
 * pSrc and its guard, until it runs, so one run reports how far past pSrc a
 * kernel reaches, whether it writes there, and its outputs.
 */
#include "ARMCM55.h"
#include "dsp/transform_functions.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "regression_checks.h"

#if defined(ARM_MATH_NEON)
#error This regression checks the fixed-point RFFT of a Cortex-M build.
#endif
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
#define HELIUM_IMAGE 1
#else
#define HELIUM_IMAGE 0
#endif
#if HELIUM_IMAGE != BOUND_EXPECT_HELIUM
#error The image does not select the paths the runner asked for.
#endif

enum { F_RFFT_Q31, F_RFFT_Q15, F_SPLIT_RFFT_Q31, F_SPLIT_RIFFT_Q31, F_SPLIT_RFFT_Q15, F_SPLIT_RIFFT_Q15, FUNCTIONS };

typedef struct {
    uint8_t function, inverse, generic;
    uint16_t n;        /* fftLen */
    uint32_t expected; /* first word in BOUND_EXPECTED, for a split stage */
} bound_case_t;

#include "rfft_input_bound_cases.h"

extern void regression_console_init(void);
extern void arm_split_rfft_q31(q31_t *, uint32_t, const q31_t *, const q31_t *, q31_t *, uint32_t);
extern void arm_split_rifft_q31(q31_t *, uint32_t, const q31_t *, const q31_t *, q31_t *, uint32_t);
extern void arm_split_rfft_q15(q15_t *, uint32_t, const q15_t *, const q15_t *, q15_t *, uint32_t);
extern void arm_split_rifft_q15(q15_t *, uint32_t, const q15_t *, const q15_t *, q15_t *, uint32_t);

#define GRANULE 32U
#define ROUND_UP(bytes) (((bytes) + GRANULE - 1U) & ~(GRANULE - 1U))
#define CANARY 0x5AU
#define MIN_N 32U
#define LENGTHS 9U  /* 32 .. 8192 */
#define MAX_ROOM 16U /* elements of room tried between pSrc and its guard */
#define SRC_MAX_BYTES ROUND_UP((BOUND_MAX_N + 2U + MAX_ROOM) * sizeof(q31_t))
#define DST_MAX_BYTES (2U * BOUND_MAX_N * sizeof(q31_t))
#define GUARD_BYTES REGRESSION_GUARD_BYTES(DST_MAX_BYTES)
#define SRC_SLOT_BYTES (GUARD_BYTES + SRC_MAX_BYTES)
#define DST_SLOT_BYTES (GUARD_BYTES + DST_MAX_BYTES)
#define SRC_END (SRC_SLOT_BYTES)
#define DST_END (SRC_END + GUARD_BYTES + DST_SLOT_BYTES)
#define ARENA_BYTES (DST_END + GUARD_BYTES)
#define REF_PAD 16U
#define REGIONS 4U
#define FPSCR_LTPSIZE_MASK (7UL << 16)
#define FPSCR_LTPSIZE_NONE (4UL << 16)

_Static_assert(BOUND_MAX_N == (MIN_N << (LENGTHS - 1U)), "the initializers below are those of 32 to BOUND_MAX_N");
_Static_assert(GUARD_BYTES % GRANULE == 0U && DST_MAX_BYTES % GRANULE == 0U,
               "the guards must start on an MPU granule");
_Static_assert(DST_MAX_BYTES >= SRC_MAX_BYTES, "the guards are sized for the largest buffer");

enum { RUN_OK, RUN_SRC_HIGH, RUN_SRC_LOW, RUN_DST_HIGH, RUN_DST_LOW, RUN_OTHER };
enum { WRONG_NONE, WRONG_STATUS, WRONG_CANARY, WRONG_INPUT, WRONG_OUTPUT };

typedef struct {
    uint32_t reach, written; /* elements past pSrc that were needed, and that changed */
    uint32_t addr, pc;       /* of the first fault past pSrc */
    int wrong;
    uint32_t element, got, want; /* the first wrong output */
} result_t;

static const uint8_t ELEMENT[FUNCTIONS] = {sizeof(q31_t), sizeof(q15_t), sizeof(q31_t), sizeof(q31_t),
                                           sizeof(q15_t), sizeof(q15_t)};
static const char *const FUNCTION_NAME[FUNCTIONS] = {"arm_rfft_q31", "arm_rfft_q15", "arm_split_rfft_q31",
                                                      "arm_split_rifft_q31", "arm_split_rfft_q15",
                                                      "arm_split_rifft_q15"};
static const char *const WRONG_NAME[] = {"", "the status is not ARM_MATH_SUCCESS",
                                         "a canary before pSrc or before pDst changed",
                                         "pSrc after the call is not the reference's", "pDst is wrong"};
static arm_status (*const INIT_Q31[LENGTHS])(arm_rfft_instance_q31 *, uint32_t, uint32_t) = {
    arm_rfft_init_32_q31, arm_rfft_init_64_q31, arm_rfft_init_128_q31, arm_rfft_init_256_q31, arm_rfft_init_512_q31,
    arm_rfft_init_1024_q31, arm_rfft_init_2048_q31, arm_rfft_init_4096_q31, arm_rfft_init_8192_q31};
static arm_status (*const INIT_Q15[LENGTHS])(arm_rfft_instance_q15 *, uint32_t, uint32_t) = {
    arm_rfft_init_32_q15, arm_rfft_init_64_q15, arm_rfft_init_128_q15, arm_rfft_init_256_q15, arm_rfft_init_512_q15,
    arm_rfft_init_1024_q15, arm_rfft_init_2048_q15, arm_rfft_init_4096_q15, arm_rfft_init_8192_q15};

/* [guard and pSrc | guard | guard and pDst | guard]: each buffer ends where a guard starts. */
static uint8_t arena[ARENA_BYTES] __ALIGNED(32);
static uint32_t ref_src[BOUND_MAX_N + 2U + REF_PAD], ref_dst[2U * BOUND_MAX_N + REF_PAD];
static arm_rfft_instance_q31 rfft_q31;
static arm_rfft_instance_q15 rfft_q15;
static jmp_buf recover_env;
static volatile uint32_t fault_addr, fault_addr_valid, fault_pc, armed;
static uintptr_t src_map, dst_map; /* first mapped byte of the two slots in the current run */

static int is_q31(unsigned function)
{
    return ELEMENT[function] == sizeof(q31_t);
}

static int is_split(unsigned function)
{
    return function >= F_SPLIT_RFFT_Q31;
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

/* Any other fault ends the run: the model would spin in the default handler
 * until the runner's timeout. */
void HardFault_Handler(void)
{
    ARM_MPU_Disable();
    printf("FAIL: HardFault, CFSR 0x%08lx, HFSR 0x%08lx\n", (unsigned long)SCB->CFSR, (unsigned long)SCB->HFSR);
    exit(1);
}

/* Map everything except the arena below src_map, the guard above pSrc with
 * the arena below dst_map, and the guard above pDst. No background map. */
static void protect(void)
{
    const uintptr_t a = (uintptr_t)arena;
    const uintptr_t span[REGIONS][2] = {
        {0U, a},
        {src_map, a + SRC_END},
        {dst_map, a + DST_END},
        {a + DST_END + GUARD_BYTES, 0U},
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
 * the start of an upper guard may be reported at its first byte, up to 16
 * bytes below the guard. */
static int faulting_guard(void)
{
    const uintptr_t a = (uintptr_t)arena, f = fault_addr;
    if (!fault_addr_valid || f < a || f >= a + ARENA_BYTES)
        return RUN_OTHER;
    if (f < src_map)
        return RUN_SRC_LOW;
    if (f < a + SRC_END - 16U)
        return RUN_OTHER;
    if (f < a + SRC_END + GUARD_BYTES)
        return RUN_SRC_HIGH;
    if (f < dst_map)
        return RUN_DST_LOW;
    return f >= a + DST_END - 16U ? RUN_DST_HIGH : RUN_OTHER;
}

/* A read of the first and of the last word of each guard must fault and be
 * attributed to that guard; otherwise no case below proves anything. */
static int guards_work(void)
{
    static const struct { uint32_t first; int guard; } probe[] = {
        {0U, RUN_SRC_LOW},
        {SRC_END, RUN_SRC_HIGH},
        {SRC_END + GUARD_BYTES, RUN_DST_LOW},
        {DST_END, RUN_DST_HIGH},
    };
    if (((MPU->TYPE >> 8) & 0xffU) < REGIONS)
    {
        printf("FAIL: the MPU has fewer than %u regions\n", REGIONS);
        return 0;
    }
    src_map = (uintptr_t)arena + GUARD_BYTES;
    dst_map = (uintptr_t)arena + SRC_END + 2U * GUARD_BYTES;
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

static uint32_t inputs(const bound_case_t *c)
{
    return c->inverse ? c->n + 2U : c->n;
}

/* The elements of pDst: the "RFFT Output Buffer Size" of transformbuffers.md,
 * and fftLen real samples for the inverse transform. */
static uint32_t outputs(const bound_case_t *c)
{
    if (c->inverse)
        return c->n;
    return HELIUM_IMAGE ? c->n + 2U : 2U * c->n;
}

/* Store the input of the case (inputs() and element() of the runner). */
static void fill(const bound_case_t *c, uint8_t *p)
{
    uint32_t state = 0x9E3779B9U ^ ((uint32_t)c->function << 24 | (uint32_t)c->inverse << 20 | c->n);
    for (uint32_t i = 0; i < inputs(c); ++i)
    {
        const uint32_t word = next(&state);
        if (is_q31(c->function))
        {
            const q31_t v = c->inverse ? (q31_t)(word ^ 0x80000000U) : (q31_t)(word >> 1) - 0x40000000;
            memcpy(p + i * sizeof(v), &v, sizeof(v));
        }
        else
        {
            const q15_t v = (q15_t)((int32_t)(word >> 16) - 0x8000);
            memcpy(p + i * sizeof(v), &v, sizeof(v));
        }
    }
}

static unsigned length_index(uint32_t n)
{
    unsigned i = 0;
    while ((MIN_N << i) < n)
        ++i;
    return i;
}

static arm_status setup(const bound_case_t *c)
{
    const unsigned li = length_index(c->n);
    if (is_q31(c->function))
    {
        return c->generic ? arm_rfft_init_q31(&rfft_q31, c->n, c->inverse, 1U)
                          : INIT_Q31[li](&rfft_q31, c->inverse, 1U);
    }
    return c->generic ? arm_rfft_init_q15(&rfft_q15, c->n, c->inverse, 1U) : INIT_Q15[li](&rfft_q15, c->inverse, 1U);
}

static void call(const bound_case_t *c, void *src, void *dst)
{
    const arm_rfft_instance_q31 *s31 = &rfft_q31;
    const arm_rfft_instance_q15 *s15 = &rfft_q15;
    switch (c->function)
    {
    case F_RFFT_Q31:
        arm_rfft_q31(s31, src, dst);
        break;
    case F_RFFT_Q15:
        arm_rfft_q15(s15, src, dst);
        break;
    case F_SPLIT_RFFT_Q31:
        arm_split_rfft_q31(src, s31->fftLenReal >> 1U, s31->pTwiddleAReal, s31->pTwiddleBReal, dst,
                           s31->twidCoefRModifier);
        break;
    case F_SPLIT_RIFFT_Q31:
        arm_split_rifft_q31(src, s31->fftLenReal >> 1U, s31->pTwiddleAReal, s31->pTwiddleBReal, dst,
                            s31->twidCoefRModifier);
        break;
    case F_SPLIT_RFFT_Q15:
        arm_split_rfft_q15(src, s15->fftLenReal >> 1U, s15->pTwiddleAReal, s15->pTwiddleBReal, dst,
                           s15->twidCoefRModifier);
        break;
    default:
        arm_split_rifft_q15(src, s15->fftLenReal >> 1U, s15->pTwiddleAReal, s15->pTwiddleBReal, dst,
                            s15->twidCoefRModifier);
        break;
    }
}

/* The lengths the library gives must be those of transformbuffers.md. */
static int documented(const bound_case_t *c)
{
    const arm_math_datatype dt = is_q31(c->function) ? ARM_MATH_Q31 : ARM_MATH_Q15;
    const bound_case_t forward = {c->function, 0U, c->generic, c->n, 0U};
    const int32_t in = arm_rifft_input_buffer_size(ARM_MATH_DEFAULT_TARGET_ARCH, dt, c->n);
    const int32_t out = arm_rfft_output_buffer_size(ARM_MATH_DEFAULT_TARGET_ARCH, dt, c->n);
    return in > 0 && (uint32_t)in == c->n + 2U && out > 0 && (uint32_t)out == outputs(&forward);
}

static int case_valid(const bound_case_t *c)
{
    const uint32_t pool = sizeof(BOUND_EXPECTED) / sizeof(BOUND_EXPECTED[0]);
    if (c->function >= FUNCTIONS || c->inverse > 1U || c->generic > 1U)
        return 0;
    if (c->n < MIN_N || c->n > BOUND_MAX_N || (c->n & (c->n - 1U)) != 0U)
        return 0;
    if (!is_split(c->function))
        return 1;
    if (!HELIUM_IMAGE)
        return 0;
    if (c->inverse != (c->function == F_SPLIT_RIFFT_Q31 || c->function == F_SPLIT_RIFFT_Q15))
        return 0;
    return c->expected <= pool && outputs(c) <= pool - c->expected;
}

/* The call on buffers with room around them. */
static void reference(const bound_case_t *c)
{
    memset(ref_src, CANARY, sizeof(ref_src));
    memset(ref_dst, CANARY, sizeof(ref_dst));
    fill(c, (uint8_t *)ref_src);
    call(c, ref_src, ref_dst);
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

/* One call with room elements between pSrc and its guard. Returns RUN_OK or
 * the guard it faulted at. */
static int run_once(const bound_case_t *c, uint32_t room, result_t *r)
{
    const uint32_t elem = ELEMENT[c->function], in = inputs(c), outs = outputs(c);
    uint8_t *const src = arena + SRC_END - (in + room) * elem;
    uint8_t *const dst = arena + DST_END - outs * elem;

    src_map = (uintptr_t)src & ~(uintptr_t)(GRANULE - 1U);
    dst_map = (uintptr_t)dst & ~(uintptr_t)(GRANULE - 1U);
    memset((void *)src_map, CANARY, (uintptr_t)(arena + SRC_END) - src_map);
    memset((void *)dst_map, CANARY, (uintptr_t)(arena + DST_END) - dst_map);
    fill(c, src);
    r->written = 0;
    r->wrong = WRONG_NONE;
    r->element = r->got = r->want = 0;

    if (setjmp(recover_env) != 0)
    {
        return faulting_guard();
    }
    armed = 1;
    protect();
    call(c, src, dst);
    armed = 0;
    ARM_MPU_Disable();

    for (const uint8_t *p = (const uint8_t *)src_map; p < src && !r->wrong; ++p)
        r->wrong = *p != CANARY ? WRONG_CANARY : WRONG_NONE;
    for (const uint8_t *p = (const uint8_t *)dst_map; p < dst && !r->wrong; ++p)
        r->wrong = *p != CANARY ? WRONG_CANARY : WRONG_NONE;
    for (uint32_t i = 0; i < room; ++i)
    {
        int changed = 0;
        for (uint32_t b = 0; b < elem; ++b)
            changed |= src[(in + i) * elem + b] != CANARY;
        r->written += (uint32_t)changed;
    }
    if (!is_split(c->function) && !r->wrong && memcmp(src, ref_src, in * elem) != 0)
        r->wrong = WRONG_INPUT;
    for (uint32_t i = 0; i < outs && !r->wrong; ++i)
    {
        const uint32_t got = word_at(dst, elem, i);
        const uint32_t want = is_split(c->function) ? BOUND_EXPECTED[c->expected + i]
                                                    : word_at((const uint8_t *)ref_dst, elem, i);
        if (got != want)
        {
            r->wrong = WRONG_OUTPUT;
            r->element = i;
            r->got = got;
            r->want = want;
        }
    }
    return RUN_OK;
}

static const char *guard_name(int rc)
{
    switch (rc)
    {
    case RUN_SRC_HIGH: return "past pSrc, beyond the room";
    case RUN_SRC_LOW: return "before pSrc";
    case RUN_DST_HIGH: return "past pDst";
    case RUN_DST_LOW: return "before pDst";
    default: return "outside the guards";
    }
}

/* Returns RUN_OK when the case could be judged, or where it faulted. The room
 * grows four bytes at a time, two elements for q15: the Helium q15 transform
 * moves its bins as 32-bit words and takes an alignment fault on a pSrc that
 * is not on a multiple of four. */
static int run_case(const bound_case_t *c, result_t *r)
{
    const uint32_t step = sizeof(q31_t) / ELEMENT[c->function];
    int rc;
    r->reach = 0;
    r->addr = r->pc = 0;
    for (uint32_t room = 0;; room += step)
    {
        rc = run_once(c, room, r);
        armed = 0;
        ARM_MPU_Disable();
        if (rc != RUN_SRC_HIGH || room >= MAX_ROOM)
            break;
        if (room == 0U)
        {
            r->addr = fault_addr;
            r->pc = fault_pc;
        }
        r->reach = room + step;
    }
    return rc;
}

int main(void)
{
    static unsigned total[FUNCTIONS], past[FUNCTIONS], reach[FUNCTIONS], written[FUNCTIONS], wrong[FUNCTIONS],
        unjudged[FUNCTIONS];
    unsigned passed = 0, failed = 0;

    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    if (!guards_work())
        return 1;
    for (unsigned i = 0; i < BOUND_CASE_COUNT; ++i)
    {
        const bound_case_t *c = &BOUND_CASES[i];
        const char *const direction = c->inverse ? "inverse" : "forward";
        const char *const init = c->generic ? "generic" : "sized";
        result_t r;
        int rc;
        if (!case_valid(c))
        {
            printf("FAIL: case %u is invalid\n", i);
            return 1;
        }
        if (!documented(c))
        {
            printf("FAIL: the library's buffer lengths for fftLen=%u are not those of transformbuffers.md\n", c->n);
            return 1;
        }
        if (setup(c) != ARM_MATH_SUCCESS)
        {
            printf("FAIL: %s fftLen=%u %s %s could not be initialized\n", FUNCTION_NAME[c->function], c->n, direction,
                   init);
            return 1;
        }
        if (!is_split(c->function))
            reference(c);
        total[c->function]++;
        rc = run_case(c, &r);
        if (rc != RUN_OK)
        {
            if (unjudged[c->function]++ == 0U)
                printf("FAIL: %s fftLen=%u %s %s: faults %s, address 0x%08lx, pc 0x%08lx\n",
                       FUNCTION_NAME[c->function], c->n, direction, init, guard_name(rc), (unsigned long)fault_addr,
                       (unsigned long)fault_pc);
            failed++;
            continue;
        }
        if (r.reach || r.written)
        {
            if (past[c->function]++ == 0U)
                printf("FAIL: %s fftLen=%u %s %s: touches %lu elements past pSrc (%lu written), address 0x%08lx, "
                       "pc 0x%08lx\n", FUNCTION_NAME[c->function], c->n, direction, init, (unsigned long)r.reach,
                       (unsigned long)r.written, (unsigned long)r.addr, (unsigned long)r.pc);
            reach[c->function] = r.reach > reach[c->function] ? r.reach : reach[c->function];
            written[c->function] = r.written > written[c->function] ? r.written : written[c->function];
        }
        if (r.wrong && wrong[c->function]++ == 0U)
            printf("FAIL: %s fftLen=%u %s %s: %s (element %lu is 0x%lx, expected 0x%lx)\n",
                   FUNCTION_NAME[c->function], c->n, direction, init, WRONG_NAME[r.wrong], (unsigned long)r.element,
                   (unsigned long)r.got, (unsigned long)r.want);
        passed += !r.reach && !r.written && !r.wrong;
        failed += r.reach || r.written || r.wrong;
    }
    for (unsigned f = 0; f < FUNCTIONS; ++f)
    {
        if (past[f])
            printf("FAIL: %s %u of %u cases touch up to %u elements past pSrc (%u written)\n", FUNCTION_NAME[f],
                   past[f], total[f], reach[f], written[f]);
        if (wrong[f])
            printf("FAIL: %s %u of %u cases give a wrong output\n", FUNCTION_NAME[f], wrong[f], total[f]);
        if (unjudged[f])
            printf("FAIL: %s %u of %u cases fault elsewhere than past pSrc, or beyond the room\n", FUNCTION_NAME[f],
                   unjudged[f], total[f]);
    }
    if (failed)
        return 1;
    printf("PASS: %u fixed-point RFFT input-bound cases (%s)\n", passed, BOUND_IMAGE);
    return 0;
}
