/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the MFCC kernels stay inside their documented buffers.
 *
 * pTmp has exactly the length arm_mfcc_tmp_buffer_size gives, which must be
 * the length of Documentation/Doxygen/src/transformbuffers.md for the RFFT
 * based MFCC. pTmp and pSrc each end at an MPU-inaccessible guard and, where
 * they start on a 32-byte MPU granule (always, except for the fixed-point
 * kernels with Helium), start right after another; otherwise canary bytes fill
 * the granule below them. pDst ends at a guard and follows canary bytes. Each
 * case makes two calls on one instance without clearing pTmp in between, so a
 * value left by the first call is there for the second to pick up.
 *
 * For arm_mfcc_f32 and arm_mfcc_f16 both outputs must equal, bit for bit, the
 * outputs of reference_f32/reference_f16: the upstream sequence of library
 * calls, given a pTmp of 2 * fftLen elements with the Nyquist bin unpacked
 * into pTmp[fftLen]. The fixed-point kernels are checked for their bounds and
 * their status only.
 *
 * A MemManage fault is recovered by rewriting the stacked return address. A
 * case that faults past pTmp runs again with more room between the documented
 * length and the guard, the room found by bisection, so one run measures how
 * far past pTmp the kernel reaches, how many of those elements it writes and
 * whether its output is then the reference's.
 */
#include "ARMCM55.h"
#include "dsp/basic_math_functions.h"
#include "dsp/complex_math_functions.h"
#include "dsp/fast_math_functions.h"
#include "dsp/matrix_functions.h"
#include "dsp/statistics_functions.h"
#include "dsp/transform_functions.h"
#include "dsp/basic_math_functions_f16.h"
#include "dsp/complex_math_functions_f16.h"
#include "dsp/fast_math_functions_f16.h"
#include "dsp/matrix_functions_f16.h"
#include "dsp/statistics_functions_f16.h"
#include "dsp/transform_functions_f16.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mfccdata.h"
#if defined(ARM_FLOAT16_SUPPORTED)
/* The two headers of Arm's MFCC test data share one include guard. */
#undef _MFCC_DATA_H_
#include "mfccdata_f16.h"
#endif
#include "regression_checks.h"

#if defined(ARM_MFCC_USE_CFFT) || defined(ARM_MATH_NEON)
#error This regression checks the RFFT based MFCC of a Cortex-M build.
#endif
#if defined(ARM_MATH_MVEF) && defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
#define HELIUM_IMAGE 1
#else
#define HELIUM_IMAGE 0
#endif
#if HELIUM_IMAGE != MFCC_EXPECT_HELIUM
#error The image does not select the paths the runner asked for.
#endif
#if defined(ARM_FLOAT16_SUPPORTED) != MFCC_EXPECT_F16
#error The image does not have the float16 support the runner asked for.
#endif

enum { K_F32, K_F16, K_Q31, K_Q15, KERNELS };
enum { BANK_LOW, BANK_NYQUIST, BANK_ARM, BANKS };
enum { IN_NOISE, IN_ALTERNATING, IN_ZERO };

typedef struct {
    uint8_t kernel, bank, inputs;
    uint16_t n; /* fftLen */
} mfcc_case_t;

#include "mfcc_tmp_cases.h"

extern void regression_console_init(void);

#define MAX_N 4096U
#define LENGTHS 8U /* 32 .. 4096 */
#define CALLS 2U
#define SYN_MEL 6U
#define SYN_DCT 5U
#define ARM_MEL 20U
#define ARM_DCT 13U
#define TMP_MAX_BYTES (3U * MAX_N * sizeof(uint32_t))
#define SRC_MAX_BYTES (MAX_N * sizeof(uint32_t))
#define DST_SLOT_BYTES 64U
#define GUARD_BYTES REGRESSION_GUARD_BYTES(2U * MAX_N * sizeof(uint32_t))
#define TMP_SLOT_BYTES (GUARD_BYTES + TMP_MAX_BYTES)
#define SRC_SLOT_BYTES (GUARD_BYTES + SRC_MAX_BYTES)
#define TMP_END (TMP_SLOT_BYTES)
#define SRC_END (TMP_END + GUARD_BYTES + SRC_SLOT_BYTES)
#define DST_END (SRC_END + GUARD_BYTES + DST_SLOT_BYTES)
#define ARENA_BYTES (DST_END + GUARD_BYTES)
#define CANARY 0x5AU
/* The Helium arm_rfft_q31 and arm_rfft_q15 load whole vectors from pSrc[2] on and so read two elements past
 * their input, which the MFCC passes on as its pSrc. That is their defect, not the MFCC's: the fixed-point
 * kernels get that much readable canary after pSrc in the Helium image. */
#define HELIUM_RFFT_OVERREAD (HELIUM_IMAGE ? 2U : 0U)
#define GRANULE 32U
#define REGIONS 5U
#define FPSCR_LTPSIZE_MASK (7UL << 16)
#define FPSCR_LTPSIZE_NONE (4UL << 16)

_Static_assert(GUARD_BYTES % GRANULE == 0U && TMP_MAX_BYTES % GRANULE == 0U && SRC_MAX_BYTES % GRANULE == 0U
               && DST_SLOT_BYTES % GRANULE == 0U, "the guards must start on an MPU granule");
_Static_assert(ARM_DCT * sizeof(uint32_t) + 8U <= DST_SLOT_BYTES, "the largest output does not fit its slot");

enum { RUN_OK, RUN_TMP_HIGH, RUN_TMP_LOW, RUN_SRC_HIGH, RUN_SRC_LOW, RUN_DST, RUN_OTHER };

typedef struct {
    uint32_t documented;  /* elements of pTmp */
    uint32_t room, written; /* elements past pTmp that were needed, and that changed */
    int outside;          /* a canary before pTmp, around pSrc or before pDst changed */
    int wrong;            /* 0, or 1 + the first call whose output or status is wrong */
} result_t;

static const uint8_t ELEMENT[KERNELS] = {sizeof(float32_t), sizeof(uint16_t), sizeof(q31_t), sizeof(q15_t)};
static const char *const KERNEL_NAME[KERNELS] = {"arm_mfcc_f32", "arm_mfcc_f16", "arm_mfcc_q31", "arm_mfcc_q15"};
static const char *const BANK_NAME[BANKS] = {"low", "nyquist", "arm"};
static const char *const INPUTS_NAME[] = {"noise,alternating", "alternating,zero", "zero,noise"};
static const uint8_t INPUTS[][CALLS] = {{IN_NOISE, IN_ALTERNATING}, {IN_ALTERNATING, IN_ZERO}, {IN_ZERO, IN_NOISE}};

static uint8_t arena[ARENA_BYTES] __ALIGNED(32);
static uint32_t window_buf[MAX_N], filter_buf[2U * MAX_N + 16U], dct_buf[SYN_MEL * SYN_DCT];
static uint32_t filter_pos[SYN_MEL], filter_len[SYN_MEL];
static uint32_t ref_src[MAX_N], ref_tmp[2U * MAX_N];
static uint32_t out[CALLS][ARM_DCT], ref_out[CALLS][ARM_DCT];
static arm_mfcc_instance_f32 mfcc_f32;
static arm_mfcc_instance_q31 mfcc_q31;
static arm_mfcc_instance_q15 mfcc_q15;
#if defined(ARM_FLOAT16_SUPPORTED)
static arm_mfcc_instance_f16 mfcc_f16;
#endif
static jmp_buf recover_env;
static volatile uint32_t fault_addr, fault_addr_valid, fault_pc, armed;
static uintptr_t tmp_map, src_map; /* first mapped byte of the two slots in the current run */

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

/* Map everything except the arena below tmp_map, the guard above pTmp with
 * the arena below src_map, and the guards above pSrc and pDst. No background
 * map. */
static void protect(void)
{
    const uintptr_t a = (uintptr_t)arena;
    const uintptr_t span[REGIONS][2] = {
        {0U, a},
        {tmp_map, a + TMP_END},
        {src_map, a + SRC_END},
        {a + SRC_END + GUARD_BYTES, a + DST_END},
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
    if (f < tmp_map)
        return RUN_TMP_LOW;
    if (f < a + TMP_END - 16U)
        return RUN_OTHER;
    if (f < a + TMP_END + GUARD_BYTES)
        return RUN_TMP_HIGH;
    if (f < src_map)
        return RUN_SRC_LOW;
    if (f < a + SRC_END - 16U)
        return RUN_OTHER;
    if (f < a + SRC_END + GUARD_BYTES)
        return RUN_SRC_HIGH;
    return f >= a + DST_END - 16U ? RUN_DST : RUN_OTHER;
}

/* A read of the first and of the last word of each guard must fault and be
 * attributed to that guard; otherwise no case below proves anything. */
static int guards_work(void)
{
    static const struct { uint32_t first, bytes; int guard; } probe[] = {
        {0U, GUARD_BYTES, RUN_TMP_LOW},
        {TMP_END, GUARD_BYTES, RUN_TMP_HIGH},
        {TMP_END + GUARD_BYTES, GUARD_BYTES, RUN_SRC_LOW},
        {SRC_END, GUARD_BYTES, RUN_SRC_HIGH},
        {DST_END, GUARD_BYTES, RUN_DST},
    };
    if (((MPU->TYPE >> 8) & 0xffU) < REGIONS)
    {
        printf("FAIL: the MPU has fewer than %u regions\n", REGIONS);
        return 0;
    }
    tmp_map = (uintptr_t)arena + GUARD_BYTES;
    src_map = (uintptr_t)arena + TMP_END + 2U * GUARD_BYTES;
    for (unsigned i = 0; i < sizeof(probe) / sizeof(probe[0]); ++i)
    {
        for (unsigned far = 0; far < 2U; ++far)
        {
            volatile const uint32_t *p = (const uint32_t *)(arena + probe[i].first + (far ? probe[i].bytes - 4U : 0U));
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

/* Store a value given in Q15 as an element of the kernel's type. */
static void put(unsigned kernel, void *p, uint32_t i, int32_t q15)
{
    switch (kernel)
    {
    case K_F32:
        ((float32_t *)p)[i] = (float32_t)q15 / 32768.0f;
        break;
#if defined(ARM_FLOAT16_SUPPORTED)
    case K_F16:
        ((float16_t *)p)[i] = (float16_t)((float32_t)q15 / 32768.0f);
        break;
#endif
    case K_Q31:
        ((q31_t *)p)[i] = (q31_t)((uint32_t)q15 << 16);
        break;
    default:
        ((q15_t *)p)[i] = (q15_t)q15;
        break;
    }
}

static void fill_input(unsigned kernel, void *p, uint32_t n, unsigned kind, uint32_t seed)
{
    uint32_t s = seed;
    for (uint32_t i = 0; i < n; ++i)
    {
        int32_t v = 0;
        if (kind == IN_NOISE)
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            v = (int32_t)(s >> 16) - 32768;
        }
        else if (kind == IN_ALTERNATING)
        {
            v = (i & 1U) ? -0x4000 : 0x4000; /* all of its energy is in the Nyquist bin */
        }
        put(kernel, p, i, v);
    }
}

/* A triangular window, SYN_MEL overlapping triangular filters over bins 1 to
 * last, each with a non-zero weight on its last bin, and a DCT matrix. The
 * float16 window is scaled by 64 / fftLen above 64, which keeps every bin
 * below 256, where its square overflows a float16. */
static void synthetic_bank(unsigned kernel, uint32_t n, uint32_t last)
{
    uint32_t edge[SYN_MEL + 2U], count = 0;
    const uint32_t scale = (kernel == K_F16 && n > 64U) ? n / 64U : 1U;
    for (uint32_t i = 0; i < n; ++i)
    {
        const uint32_t d = i < n - 1U - i ? i : n - 1U - i;
        put(kernel, window_buf, i, (int32_t)((0x1000U + (0x6000U * d) / (n / 2U)) / scale));
    }
    for (uint32_t j = 0; j < SYN_MEL + 2U; ++j)
    {
        edge[j] = 1U + ((last - 1U) * j * j) / ((SYN_MEL + 1U) * (SYN_MEL + 1U));
    }
    for (uint32_t f = 0; f < SYN_MEL; ++f)
    {
        filter_pos[f] = edge[f];
        filter_len[f] = edge[f + 2U] - edge[f] + 1U;
        for (uint32_t b = 0; b < filter_len[f]; ++b)
        {
            const uint32_t d = b < filter_len[f] - 1U - b ? b : filter_len[f] - 1U - b;
            put(kernel, filter_buf, count++, (int32_t)(0x0800U + (0x6000U * d) / filter_len[f]));
        }
    }
    for (uint32_t r = 0; r < SYN_DCT; ++r)
    {
        for (uint32_t c = 0; c < SYN_MEL; ++c)
        {
            put(kernel, dct_buf, r * SYN_MEL + c, ((int32_t)((r * 5U + c * 3U) % 11U) - 5) * 0x0A00);
        }
    }
}

#define ARM_INIT(T, N, C)                                                                          \
    arm_mfcc_init_##T(&mfcc_##T, N, ARM_MEL, ARM_DCT, mfcc_dct_coefs_config1_##T,                  \
                      mfcc_filter_pos_config##C##_##T, mfcc_filter_len_config##C##_##T,            \
                      mfcc_filter_coefs_config##C##_##T, mfcc_window_coefs_config##C##_##T)

/* Initialize the instance of the case: a synthetic bank, or the configuration
 * Arm's MFCC suites use for this fftLen. */
#define DEFINE_SETUP(T, CT)                                                                        \
    static arm_status setup_##T(const mfcc_case_t *t)                                              \
    {                                                                                              \
        if (t->bank != BANK_ARM)                                                                   \
            return arm_mfcc_init_##T(&mfcc_##T, t->n, SYN_MEL, SYN_DCT, (const CT *)dct_buf,       \
                                     filter_pos, filter_len, (const CT *)filter_buf,               \
                                     (const CT *)window_buf);                                      \
        switch (t->n)                                                                              \
        {                                                                                          \
        case 256U: return ARM_INIT(T, 256U, 3);                                                    \
        case 512U: return ARM_INIT(T, 512U, 2);                                                    \
        case 1024U: return ARM_INIT(T, 1024U, 1);                                                  \
        default: return ARM_MATH_ARGUMENT_ERROR;                                                   \
        }                                                                                          \
    }

DEFINE_SETUP(f32, float32_t)
DEFINE_SETUP(q31, q31_t)
DEFINE_SETUP(q15, q15_t)
#if defined(ARM_FLOAT16_SUPPORTED)
DEFINE_SETUP(f16, float16_t)
#endif

static arm_status setup(const mfcc_case_t *t)
{
    if (t->bank != BANK_ARM)
        synthetic_bank(t->kernel, t->n, t->bank == BANK_NYQUIST ? t->n / 2U : t->n / 2U - 1U);
    switch (t->kernel)
    {
    case K_F32: return setup_f32(t);
#if defined(ARM_FLOAT16_SUPPORTED)
    case K_F16: return setup_f16(t);
#endif
    case K_Q31: return setup_q31(t);
    case K_Q15: return setup_q15(t);
    default: return ARM_MATH_ARGUMENT_ERROR;
    }
}

static arm_status call(unsigned kernel, void *src, void *dst, void *tmp)
{
    switch (kernel)
    {
    case K_F32:
        arm_mfcc_f32(&mfcc_f32, src, dst, tmp);
        return ARM_MATH_SUCCESS;
#if defined(ARM_FLOAT16_SUPPORTED)
    case K_F16:
        arm_mfcc_f16(&mfcc_f16, src, dst, tmp);
        return ARM_MATH_SUCCESS;
#endif
    case K_Q31: return arm_mfcc_q31(&mfcc_q31, src, dst, tmp);
    case K_Q15: return arm_mfcc_q15(&mfcc_q15, src, dst, tmp);
    default: return ARM_MATH_ARGUMENT_ERROR;
    }
}

/* The length of the RFFT based "MFCC Temporary Buffer Size 1" table of
 * transformbuffers.md, in elements of the kernel's type. */
static uint32_t table_length(unsigned kernel, uint32_t n)
{
    if (kernel == K_F32 || kernel == K_F16)
        return n;
    return HELIUM_IMAGE ? n + 2U : 2U * n;
}

static int32_t library_length(unsigned kernel, uint32_t n)
{
    static const arm_math_datatype dt[KERNELS] = {ARM_MATH_F32, ARM_MATH_F16, ARM_MATH_Q31, ARM_MATH_Q15};
    return arm_mfcc_tmp_buffer_size(ARM_MATH_DEFAULT_TARGET_ARCH, dt[kernel], n, 1, 0);
}

/* The upstream arm_mfcc_f32 for a pTmp of 2 * fftLen elements, with the
 * Nyquist bin unpacked into pTmp[fftLen] as the upstream arm_mfcc_f16 does. */
static void reference_f32(const arm_mfcc_instance_f32 *S, float32_t *pSrc, float32_t *pDst, float32_t *pTmp)
{
    float32_t maxValue, result;
    uint32_t index;
    const float32_t *coefs = S->filterCoefs;
    arm_matrix_instance_f32 dct;

    arm_absmax_f32(pSrc, S->fftLen, &maxValue, &index);
    if (maxValue != 0.0f)
    {
        arm_scale_f32(pSrc, 1.0f / maxValue, pSrc, S->fftLen);
    }
    arm_mult_f32(pSrc, S->windowCoefs, pSrc, S->fftLen);
    arm_rfft_fast_f32(&(S->rfft), pSrc, pTmp, 0);
    pTmp[S->fftLen] = pTmp[1];
    pTmp[S->fftLen + 1] = 0.0f;
    pTmp[1] = 0.0f;
    arm_cmplx_mag_f32(pTmp, pSrc, S->fftLen);
    if (maxValue != 0.0f)
    {
        arm_scale_f32(pSrc, maxValue, pSrc, S->fftLen);
    }
    for (uint32_t i = 0; i < S->nbMelFilters; i++)
    {
        arm_dot_prod_f32(pSrc + S->filterPos[i], coefs, S->filterLengths[i], &result);
        coefs += S->filterLengths[i];
        pTmp[i] = result;
    }
    arm_offset_f32(pTmp, 1.0e-6f, pTmp, S->nbMelFilters);
    arm_vlog_f32(pTmp, pTmp, S->nbMelFilters);
    dct.numRows = S->nbDctOutputs;
    dct.numCols = S->nbMelFilters;
    dct.pData = (float32_t *)S->dctCoefs;
    arm_mat_vec_mult_f32(&dct, pTmp, pDst);
}

#if defined(ARM_FLOAT16_SUPPORTED)
/* The upstream arm_mfcc_f16 for a pTmp of 2 * fftLen elements. */
static void reference_f16(const arm_mfcc_instance_f16 *S, float16_t *pSrc, float16_t *pDst, float16_t *pTmp)
{
    float16_t maxValue, result;
    uint32_t index;
    const float16_t *coefs = S->filterCoefs;
    arm_matrix_instance_f16 dct;

    arm_absmax_f16(pSrc, S->fftLen, &maxValue, &index);
    if ((_Float16)maxValue != 0.0f16)
    {
        arm_scale_f16(pSrc, 1.0f16 / (_Float16)maxValue, pSrc, S->fftLen);
    }
    arm_mult_f16(pSrc, S->windowCoefs, pSrc, S->fftLen);
    arm_rfft_fast_f16(&(S->rfft), pSrc, pTmp, 0);
    pTmp[S->fftLen] = pTmp[1];
    pTmp[S->fftLen + 1] = 0.0f16;
    pTmp[1] = 0.0f;
    arm_cmplx_mag_f16(pTmp, pSrc, S->fftLen);
    if ((_Float16)maxValue != 0.0f16)
    {
        arm_scale_f16(pSrc, maxValue, pSrc, S->fftLen);
    }
    for (uint32_t i = 0; i < S->nbMelFilters; i++)
    {
        arm_dot_prod_f16(pSrc + S->filterPos[i], coefs, S->filterLengths[i], &result);
        coefs += S->filterLengths[i];
        pTmp[i] = result;
    }
    arm_offset_f16(pTmp, 1.0e-4f16, pTmp, S->nbMelFilters);
    arm_vlog_f16(pTmp, pTmp, S->nbMelFilters);
    dct.numRows = S->nbDctOutputs;
    dct.numCols = S->nbMelFilters;
    dct.pData = (float16_t *)S->dctCoefs;
    arm_mat_vec_mult_f16(&dct, pTmp, pDst);
}
#endif

static int has_reference(unsigned kernel)
{
    return kernel == K_F32 || kernel == K_F16;
}

static uint32_t seed_of(const mfcc_case_t *t, unsigned k)
{
    return 0x9E3779B9U * (t->n + 17U * t->kernel + 5U * t->bank + 3U * t->inputs + k + 1U);
}

static void reference(const mfcc_case_t *t, unsigned k)
{
    memset(ref_tmp, 0, sizeof(ref_tmp));
    fill_input(t->kernel, ref_src, t->n, INPUTS[t->inputs][k], seed_of(t, k));
    if (t->kernel == K_F32)
        reference_f32(&mfcc_f32, (float32_t *)ref_src, (float32_t *)ref_out[k], (float32_t *)ref_tmp);
#if defined(ARM_FLOAT16_SUPPORTED)
    else
        reference_f16(&mfcc_f16, (float16_t *)ref_src, (float16_t *)ref_out[k], (float16_t *)ref_tmp);
#endif
}

static int nonfinite(unsigned kernel, const void *p)
{
    return kernel == K_F32 ? regression_nonfinite_f32(p) : kernel == K_F16 ? regression_nonfinite_f16(p) : 0;
}

/* CALLS calls on the instance, with room_words 32-bit words between the
 * documented pTmp and its guard. */
static int run_once(const mfcc_case_t *t, uint32_t room_words, result_t *r)
{
    const uint32_t elem = ELEMENT[t->kernel];
    const uint32_t nb_dct = t->bank == BANK_ARM ? ARM_DCT : SYN_DCT;
    const uint32_t doc_bytes = r->documented * elem, room_bytes = room_words * sizeof(uint32_t);
    const uint32_t src_pad = has_reference(t->kernel) ? 0U : HELIUM_RFFT_OVERREAD * elem;
    uint8_t *const tmp = arena + TMP_END - room_bytes - doc_bytes;
    uint8_t *const src = arena + SRC_END - src_pad - t->n * elem;
    uint8_t *const dst = arena + DST_END - nb_dct * elem;
    uint8_t *const dst_slot = arena + DST_END - DST_SLOT_BYTES;

    tmp_map = (uintptr_t)tmp & ~(uintptr_t)(GRANULE - 1U);
    src_map = (uintptr_t)src & ~(uintptr_t)(GRANULE - 1U);
    memset((void *)tmp_map, CANARY, (uintptr_t)(arena + TMP_END) - tmp_map);
    memset((void *)src_map, CANARY, (uintptr_t)(arena + SRC_END) - src_map);
    memset(dst_slot, CANARY, DST_SLOT_BYTES);
    r->room = room_bytes / elem;
    r->written = 0;
    r->outside = 0;
    r->wrong = 0;

    if (setjmp(recover_env) != 0)
    {
        return faulting_guard();
    }
    for (unsigned k = 0; k < CALLS; ++k)
    {
        arm_status status;
        fill_input(t->kernel, src, t->n, INPUTS[t->inputs][k], seed_of(t, k));
        armed = 1;
        protect();
        status = call(t->kernel, src, dst, tmp);
        armed = 0;
        ARM_MPU_Disable();
        memcpy(out[k], dst, nb_dct * elem);
        if (status != ARM_MATH_SUCCESS && !r->wrong)
            r->wrong = 1 + (int)k;
        for (uint32_t i = 0; i < nb_dct && !r->wrong; ++i)
        {
            if (nonfinite(t->kernel, (const uint8_t *)out[k] + i * elem))
                r->wrong = 1 + (int)k;
        }
        if (has_reference(t->kernel) && !r->wrong && memcmp(out[k], ref_out[k], nb_dct * elem) != 0)
            r->wrong = 1 + (int)k;
    }
    for (const uint8_t *p = (const uint8_t *)tmp_map; p < tmp; ++p)
        r->outside |= *p != CANARY;
    for (const uint8_t *p = (const uint8_t *)src_map; p < src; ++p)
        r->outside |= *p != CANARY;
    for (const uint8_t *p = src + t->n * elem; p < arena + SRC_END; ++p)
        r->outside |= *p != CANARY;
    for (const uint8_t *p = dst_slot; p < dst; ++p)
        r->outside |= *p != CANARY;
    for (uint32_t i = 0; i < r->room; ++i)
    {
        int changed = 0;
        for (uint32_t b = 0; b < elem; ++b)
            changed |= tmp[doc_bytes + i * elem + b] != CANARY;
        r->written += (uint32_t)changed;
    }
    return RUN_OK;
}

static const char *guard_name(int rc)
{
    switch (rc)
    {
    case RUN_TMP_HIGH: return "past pTmp";
    case RUN_TMP_LOW: return "before pTmp";
    case RUN_SRC_HIGH: return "past pSrc";
    case RUN_SRC_LOW: return "before pSrc";
    case RUN_DST: return "past pDst";
    default: return "outside the guards";
    }
}

static unsigned unmeasured[KERNELS]; /* cases per kernel that faulted where no room can be added */

/* Returns 0 when the case could be measured. */
static int run_case(const mfcc_case_t *t, result_t *r)
{
    const uint32_t doc_bytes = r->documented * ELEMENT[t->kernel];
    uint32_t low = 0, high = (TMP_MAX_BYTES - doc_bytes) / sizeof(uint32_t);
    int rc = run_once(t, 0, r);
    armed = 0;
    ARM_MPU_Disable();
    if (rc == RUN_OK)
        return 0;
    if (rc == RUN_TMP_HIGH)
    {
        /* The smallest room without a fault, between low (faults) and high. */
        rc = run_once(t, high, r);
        armed = 0;
        ARM_MPU_Disable();
        while (rc == RUN_OK && high - low > 1U)
        {
            const uint32_t mid = low + (high - low) / 2U;
            const int probe = run_once(t, mid, r);
            armed = 0;
            ARM_MPU_Disable();
            if (probe == RUN_OK)
                high = mid;
            else if (probe == RUN_TMP_HIGH)
                low = mid;
            else
                rc = probe;
        }
        if (rc == RUN_OK)
        {
            rc = run_once(t, high, r);
            armed = 0;
            ARM_MPU_Disable();
        }
        if (rc == RUN_OK)
            return 0;
    }
    if (unmeasured[t->kernel]++ == 0U)
        printf("FAIL: %s fftLen=%u bank=%s inputs=%s faults %s, address 0x%08lx, pc 0x%08lx\n",
               KERNEL_NAME[t->kernel], t->n, BANK_NAME[t->bank], INPUTS_NAME[t->inputs], guard_name(rc),
               (unsigned long)fault_addr, (unsigned long)fault_pc);
    return 1;
}

static int case_valid(const mfcc_case_t *t)
{
    if (t->kernel >= KERNELS || t->bank >= BANKS || t->inputs >= sizeof(INPUTS) / sizeof(INPUTS[0]))
        return 0;
#if !defined(ARM_FLOAT16_SUPPORTED)
    if (t->kernel == K_F16)
        return 0;
#endif
    if (t->n < 32U || t->n > MAX_N || (t->n & (t->n - 1U)) != 0U)
        return 0;
    return t->bank != BANK_ARM || t->n == 256U || t->n == 512U || t->n == 1024U;
}

static unsigned length_index(uint32_t n)
{
    unsigned i = 0;
    while ((32U << i) < n)
        ++i;
    return i;
}

int main(void)
{
    static unsigned total[KERNELS][LENGTHS], bound[KERNELS][LENGTHS], touched[KERNELS][LENGTHS],
        written[KERNELS][LENGTHS];
    unsigned kernel_total[KERNELS] = {0}, kernel_bound[KERNELS] = {0}, kernel_wrong[KERNELS] = {0};
    unsigned passed = 0, failed = 0;
    const unsigned cases = sizeof(MFCC_CASES) / sizeof(MFCC_CASES[0]);

    regression_console_init();
    SCB->SHCSR |= SCB_SHCSR_MEMFAULTENA_Msk;
    if (!guards_work())
        return 1;
    for (unsigned i = 0; i < cases; ++i)
    {
        const mfcc_case_t *t = &MFCC_CASES[i];
        result_t r;
        if (!case_valid(t))
        {
            printf("FAIL: case %u is invalid\n", i);
            return 1;
        }
        const unsigned li = length_index(t->n);
        const int32_t length = library_length(t->kernel, t->n);
        if (length <= 0 || (uint32_t)length != table_length(t->kernel, t->n))
        {
            printf("FAIL: arm_mfcc_tmp_buffer_size gives %ld elements for %s fftLen=%u, the documented table %lu\n",
                   (long)length, KERNEL_NAME[t->kernel], t->n, (unsigned long)table_length(t->kernel, t->n));
            return 1;
        }
        if (setup(t) != ARM_MATH_SUCCESS)
        {
            printf("FAIL: %s fftLen=%u bank=%s could not be initialized\n", KERNEL_NAME[t->kernel], t->n,
                   BANK_NAME[t->bank]);
            return 1;
        }
        if (has_reference(t->kernel))
        {
            for (unsigned k = 0; k < CALLS; ++k)
                reference(t, k);
        }
        r.documented = (uint32_t)length;
        total[t->kernel][li]++;
        kernel_total[t->kernel]++;
        if (run_case(t, &r))
        {
            failed++;
            continue;
        }
        const int out_of_bounds = r.room || r.written || r.outside;
        if (out_of_bounds)
        {
            if (kernel_bound[t->kernel]++ == 0U)
                printf("FAIL: %s fftLen=%u bank=%s inputs=%s touches %lu elements past the documented %lu of pTmp "
                       "(%lu written)%s\n", KERNEL_NAME[t->kernel], t->n, BANK_NAME[t->bank],
                       INPUTS_NAME[t->inputs], (unsigned long)r.room, (unsigned long)r.documented,
                       (unsigned long)r.written, r.outside ? "; a canary before pTmp, around pSrc or before pDst changed" : "");
            bound[t->kernel][li]++;
            touched[t->kernel][li] = r.room > touched[t->kernel][li] ? r.room : touched[t->kernel][li];
            written[t->kernel][li] = r.written > written[t->kernel][li] ? r.written : written[t->kernel][li];
        }
        if (r.wrong && kernel_wrong[t->kernel]++ == 0U)
            printf("FAIL: %s fftLen=%u bank=%s inputs=%s call %d: %s\n", KERNEL_NAME[t->kernel], t->n,
                   BANK_NAME[t->bank], INPUTS_NAME[t->inputs], r.wrong - 1,
                   has_reference(t->kernel) ? "the output is not the reference's, or is not finite"
                                            : "the status is not ARM_MATH_SUCCESS");
        passed += !out_of_bounds && !r.wrong;
        failed += out_of_bounds || r.wrong;
    }
    for (unsigned k = 0; k < KERNELS; ++k)
    {
        if (kernel_bound[k])
        {
            for (unsigned li = 0; li < LENGTHS; ++li)
            {
                if (total[k][li])
                    printf("%s fftLen %u: %u of %u cases; past pTmp up to %u elements touched, %u written\n",
                           KERNEL_NAME[k], 32U << li, bound[k][li], total[k][li], touched[k][li], written[k][li]);
            }
            printf("FAIL: %s %u of %u cases touch memory outside the documented buffers\n", KERNEL_NAME[k],
                   kernel_bound[k], kernel_total[k]);
        }
        if (kernel_wrong[k])
            printf("FAIL: %s %u of %u cases give a wrong output or status\n", KERNEL_NAME[k], kernel_wrong[k],
                   kernel_total[k]);
        if (unmeasured[k])
            printf("FAIL: %s %u of %u cases fault elsewhere than past pTmp, or beyond the room\n", KERNEL_NAME[k],
                   unmeasured[k], kernel_total[k]);
    }
    if (failed)
        return 1;
    printf("PASS: %u MFCC buffer cases (%s)\n", passed, MFCC_IMAGE);
    return 0;
}
