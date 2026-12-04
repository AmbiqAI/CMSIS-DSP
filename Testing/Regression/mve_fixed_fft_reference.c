/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the plain C fixed-point FFTs of Testing/hct/host_reference/helium_order give the bits of
 * the Helium kernels they stand for.
 *
 * Each one is linked next to its Helium kernel under the name helium_order_<kernel>. Both run on the same inputs at
 * every length, in both directions, with and without bit reversal, and every output element must be the same, as
 * must the input buffer, which the real transforms may overwrite.
 *
 * PLANT_DIFFERENCE builds the negative control: one output element of every model is changed before the comparison.
 */
#include "ARMCM55.h"
#include "dsp/transform_functions.h"
#include <stdio.h>
#include <string.h>

#if !defined(ARM_MATH_MVEI) || defined(ARM_MATH_AUTOVECTORIZE)
#error This regression requires the handwritten MVE integer kernels.
#endif

extern void regression_console_init(void);

#define MAX_REAL 8192U
#define SLACK 2U
#define CANARY 0x5A
#define KINDS 5U
#define SHOWN 4U

static uint32_t rng_state = 0x1234ABCDU;

static uint32_t next_u32(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

typedef struct
{
    const char *name;
    unsigned cases;
    unsigned failed_cases;
    unsigned elements;
    unsigned failed_elements;
} tally_t;

/* Full range, values near zero, the extremes (-1 times -1 saturates), and full-scale DC and Nyquist, whose real
 * transforms put two full-scale values in the sum or difference of bin 0. */
static int32_t next_value(unsigned kind, unsigned i, int32_t lowest, int32_t highest, unsigned bits)
{
    const int32_t edges[5] = {lowest, highest, 0, -1, 1};
    const uint32_t r = next_u32();

    if (kind >= 3U)
    {
        return (kind == 4U && (i & 1U) != 0U) ? lowest : highest;
    }
    if (kind == 0U)
    {
        return (int32_t)r >> (32U - bits);
    }
    return (kind == 1U) ? (int32_t)((r >> 8) % 9U) - 4 : edges[(r >> 8) % 5U];
}

#define FIXED_FFT(T, BITS, LOWEST, HIGHEST)                                                                       \
    extern void helium_order_arm_cfft_##T(const arm_cfft_instance_##T *S, T##_t *p, uint8_t inverse,              \
                                          uint8_t bitReverse);                                                    \
    extern void helium_order_arm_rfft_##T(const arm_rfft_instance_##T *S, T##_t *pSrc, T##_t *pDst);              \
    static T##_t in_kernel_##T[MAX_REAL + 2U + SLACK], in_model_##T[MAX_REAL + 2U + SLACK];                       \
    static T##_t out_kernel_##T[MAX_REAL + 2U + SLACK], out_model_##T[MAX_REAL + 2U + SLACK];                     \
                                                                                                                  \
    static void fill_##T(unsigned count, unsigned kind)                                                           \
    {                                                                                                             \
        unsigned i;                                                                                               \
                                                                                                                  \
        memset(in_kernel_##T, CANARY, sizeof in_kernel_##T);                                                      \
        memset(out_kernel_##T, CANARY, sizeof out_kernel_##T);                                                    \
        memset(out_model_##T, CANARY, sizeof out_model_##T);                                                      \
        for (i = 0U; i < count; i++)                                                                              \
        {                                                                                                         \
            in_kernel_##T[i] = (T##_t)next_value(kind, i, LOWEST, HIGHEST, BITS);                                 \
        }                                                                                                         \
        memcpy(in_model_##T, in_kernel_##T, sizeof in_model_##T);                                                 \
    }                                                                                                             \
                                                                                                                  \
    static unsigned differing_##T(const tally_t *tally, const T##_t *kernel, const T##_t *model, unsigned count,  \
                                  unsigned n, unsigned flags)                                                     \
    {                                                                                                             \
        unsigned i, wrong = 0U;                                                                                   \
                                                                                                                  \
        for (i = 0U; i < count; i++)                                                                              \
        {                                                                                                         \
            if (kernel[i] != model[i])                                                                            \
            {                                                                                                     \
                if (tally->failed_elements + wrong < SHOWN)                                                       \
                {                                                                                                 \
                    printf("  %s n=%u flags=%u [%u] helium %ld model %ld\n", tally->name, n, flags, i,            \
                           (long)kernel[i], (long)model[i]);                                                      \
                }                                                                                                 \
                wrong++;                                                                                          \
            }                                                                                                     \
        }                                                                                                         \
        return wrong;                                                                                             \
    }                                                                                                             \
                                                                                                                  \
    /* Compares the whole buffers, so the canaries past the data too. */                                          \
    static void judge_##T(tally_t *tally, unsigned n, unsigned flags, unsigned planted)                           \
    {                                                                                                             \
        unsigned wrong;                                                                                           \
                                                                                                                  \
        out_model_##T[planted] = (T##_t)(out_model_##T[planted] ^ PLANTED_BIT);                                   \
        wrong = differing_##T(tally, out_kernel_##T, out_model_##T, MAX_REAL + 2U + SLACK, n, flags);             \
        wrong += differing_##T(tally, in_kernel_##T, in_model_##T, MAX_REAL + 2U + SLACK, n, flags);              \
        tally->cases++;                                                                                           \
        tally->elements += n;                                                                                     \
        tally->failed_elements += wrong;                                                                          \
        tally->failed_cases += (wrong != 0U) ? 1U : 0U;                                                           \
    }                                                                                                             \
                                                                                                                  \
    static unsigned run_##T(tally_t *complex_tally, tally_t *real_tally)                                          \
    {                                                                                                             \
        unsigned n, flags, kind, bad_status = 0U;                                                                 \
                                                                                                                  \
        for (n = 16U; n <= MAX_REAL / 2U; n *= 2U)                                                                \
        {                                                                                                         \
            for (flags = 0U; flags < 4U; flags++)                                                                 \
            {                                                                                                     \
                for (kind = 0U; kind < KINDS; kind++)                                                             \
                {                                                                                                 \
                    arm_cfft_instance_##T c;                                                                      \
                    arm_rfft_instance_##T r;                                                                      \
                                                                                                                  \
                    if (arm_cfft_init_##T(&c, (uint16_t)n) != ARM_MATH_SUCCESS ||                                 \
                        arm_rfft_init_##T(&r, 2U * n, flags & 1U, flags >> 1) != ARM_MATH_SUCCESS)                \
                    {                                                                                             \
                        bad_status++;                                                                             \
                        continue;                                                                                 \
                    }                                                                                             \
                    fill_##T(2U * n, kind);                                                                       \
                    memcpy(out_kernel_##T, in_kernel_##T, 2U * n * sizeof(T##_t));                                \
                    memcpy(out_model_##T, in_kernel_##T, 2U * n * sizeof(T##_t));                                 \
                    arm_cfft_##T(&c, out_kernel_##T, (uint8_t)(flags & 1U), (uint8_t)(flags >> 1));               \
                    helium_order_arm_cfft_##T(&c, out_model_##T, (uint8_t)(flags & 1U), (uint8_t)(flags >> 1));   \
                    judge_##T(complex_tally, 2U * n, flags, n);                                                   \
                                                                                                                  \
                    fill_##T(2U * n + 2U, kind);                                                                  \
                    arm_rfft_##T(&r, in_kernel_##T, out_kernel_##T);                                              \
                    helium_order_arm_rfft_##T(&r, in_model_##T, out_model_##T);                                   \
                    judge_##T(real_tally, 2U * n, flags, n);                                                      \
                }                                                                                                 \
            }                                                                                                     \
        }                                                                                                         \
        return bad_status;                                                                                        \
    }

#if defined(PLANT_DIFFERENCE)
#define PLANTED_BIT 1
#else
#define PLANTED_BIT 0
#endif

FIXED_FFT(q15, 16U, -32768, 32767)
FIXED_FFT(q31, 32U, INT32_MIN, INT32_MAX)

int main(void)
{
    tally_t tallies[4] = {{"arm_cfft_q15", 0U, 0U, 0U, 0U},
                          {"arm_rfft_q15", 0U, 0U, 0U, 0U},
                          {"arm_cfft_q31", 0U, 0U, 0U, 0U},
                          {"arm_rfft_q31", 0U, 0U, 0U, 0U}};
    unsigned i, failed = 0U, cases = 0U, elements = 0U, bad_status;

    regression_console_init();
    bad_status = run_q15(&tallies[0], &tallies[1]);
    bad_status += run_q31(&tallies[2], &tallies[3]);
    if (bad_status != 0U)
    {
        printf("FAIL: %u initializations refused\n", bad_status);
        failed = 1U;
    }
    for (i = 0U; i < 4U; i++)
    {
        cases += tallies[i].cases;
        elements += tallies[i].elements;
        if (tallies[i].failed_cases != 0U)
        {
            printf("FAIL: %s %u of %u cases (%u of %u elements)\n", tallies[i].name, tallies[i].failed_cases,
                   tallies[i].cases, tallies[i].failed_elements, tallies[i].elements);
            failed = 1U;
        }
    }
    if (failed == 0U)
    {
        printf("PASS: %u fixed-point FFT cases, %u elements\n", cases, elements);
    }
    return (int)failed;
}
