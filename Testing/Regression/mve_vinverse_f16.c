/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression for arm_vinverse_f16. Built for Helium and for the
 * plain C path; both images must pass.
 *
 * The Helium loop took 1/x from vrecip_hiprec_f16, a Newton iteration that
 * returned 65504 for +-0, -inf or wrong values for subnormals and from 2^14
 * up, and was one unit from the rounded reciprocal for about a quarter of
 * the normals. Every path must now return 1/x rounded to float16: the
 * runner's table (run_mve_vinverse_f16.py) holds it for every magnitude, a
 * negative input takes the negated value, and a NaN needs a NaN.
 *
 * Every float16 bit pattern is an input three times: in order, in blocks of
 * 8, 16, 24 and 248 so that each meets the Helium loop; in an order that
 * puts zeros, subnormals, large values, infinities and NaN into vectors of
 * normals; and in place. Blocks of every remainder up to 9 and of 15 to 17
 * and 23 take the tail. Each output block is followed by a canary. Float16
 * values are handled as bits.
 */
#include "ARMCM55.h"
#include "dsp/fast_math_functions_f16.h"
#include <stdio.h>
#include <string.h>

#include "vinverse_f16_table.h"

#define CANARY 0x5A5AU
#define UNWRITTEN 0x7E01U
#define REPORT_LIMIT 12U
#define CHUNK 256U
/* An odd multiplier: input k of the mixed pass is k * MIX modulo 65536, every pattern once. */
#define MIX 40503U

#if defined(ARM_MATH_MVE_FLOAT16)
#define IMAGE "helium"
#else
#define IMAGE "scalar"
#endif

extern void regression_console_init(void);

static uint16_t in16[CHUNK + 1U], out16[CHUNK + 1U], source[CHUNK];
static unsigned failures, outputs, blocks, reported;
static uint8_t failed[65536U / 8U];

static int is_nan(uint16_t bits)
{
    return (bits & 0x7C00U) == 0x7C00U && (bits & 0x03FFU) != 0U;
}

static void check(uint16_t x, uint16_t got)
{
    const uint16_t want = (uint16_t)(VINV16_EXPECTED[x & 0x7FFFU] ^ (x & 0x8000U));
    const int right = is_nan(x) ? is_nan(got) : got == want;
    outputs++;
    if (right)
    {
        return;
    }
    if (reported < REPORT_LIMIT)
    {
        reported++;
        printf("  1/0x%04X: 0x%04X, expected 0x%04X\n", (unsigned)x, (unsigned)got, (unsigned)want);
    }
    failures++;
    failed[x >> 3] |= (uint8_t)(1U << (x & 7U));
}

/* One call on in16[0..n) into out16, or in place, then the check of each output and of the canary. */
static void run(uint32_t n, int in_place)
{
    uint16_t *dst = in_place ? in16 : out16;
    memcpy(source, in16, n * sizeof(uint16_t));
    if (!in_place)
    {
        for (uint32_t i = 0; i < n; i++)
        {
            out16[i] = UNWRITTEN;
        }
    }
    dst[n] = CANARY;
    arm_vinverse_f16((const float16_t *)(const void *)in16, (float16_t *)(void *)dst, n);
    blocks++;
    if (dst[n] != CANARY)
    {
        printf("FAIL: arm_vinverse_f16 wrote past %lu outputs\n", (unsigned long)n);
    }
    for (uint32_t i = 0; i < n; i++)
    {
        check(source[i], dst[i]);
    }
}

static unsigned count_failed(void)
{
    unsigned n = 0;
    for (uint32_t i = 0; i < sizeof(failed); i++)
    {
        for (uint8_t b = failed[i]; b; b &= (uint8_t)(b - 1U))
        {
            n++;
        }
    }
    return n;
}

int main(void)
{
    static const uint32_t whole[] = {8U, 16U, 24U, 248U};
    static const uint32_t tails[] = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 9U, 15U, 17U, 23U};
    uint32_t k = 0, w = 0;

    regression_console_init();
    /* In order, in whole vectors of varying length. */
    while (k < 65536U)
    {
        uint32_t n = whole[w++ % 4U];
        n = n < 65536U - k ? n : 65536U - k;
        for (uint32_t i = 0; i < n; i++)
        {
            in16[i] = (uint16_t)(k + i);
        }
        run(n, 0);
        k += n;
    }
    /* Mixed, then in place, in blocks of 248. */
    for (int in_place = 0; in_place < 2; in_place++)
    {
        for (k = 0; k < 65536U; k += 248U)
        {
            const uint32_t n = 65536U - k < 248U ? 65536U - k : 248U;
            for (uint32_t i = 0; i < n; i++)
            {
                in16[i] = (uint16_t)((k + i) * MIX);
            }
            run(n, in_place);
        }
    }
    /* Every tail length, drawn from the mixed order. */
    k = 0;
    for (w = 0; w < 64U; w++)
    {
        const uint32_t n = tails[w % (sizeof(tails) / sizeof(tails[0]))];
        for (uint32_t i = 0; i < n; i++, k++)
        {
            in16[i] = (uint16_t)(k * MIX + 0x1234U);
        }
        run(n, 0);
    }
    if (failures)
    {
        printf("FAIL: arm_vinverse_f16 %u of 65536 inputs (%u of %u outputs)\n", count_failed(), failures, outputs);
    }
    else
    {
        printf("INFO: %u outputs in %u blocks\n", outputs, blocks);
        printf("PASS: 65536 vinverse inputs (" IMAGE ")\n");
    }
    return 0;
}
