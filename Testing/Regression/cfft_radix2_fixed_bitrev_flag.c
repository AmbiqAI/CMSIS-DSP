/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Corstone-300 regression: arm_cfft_radix2_q15 and arm_cfft_radix2_q31 honour bitReverseFlag. With the flag
 * at 0 the output must stay in bit-reversed order: element i of a flag-0 call equals element rev(i) of a flag-1
 * call on the same input. Every length 16 to 4096, forward and inverse, both types: 36 cases. Each buffer is
 * followed by canary words that must survive the call. An FNV-1a hash of both outputs is printed so that images
 * of different paths, compilers or kernels can be compared bit for bit.
 */
#include "ARMCM55.h"
#include "dsp/transform_functions.h"
#include <stdio.h>
#include <string.h>

#if defined(ARM_MATH_MVEI)
#define PATH_NAME "helium"
#elif defined(ARM_MATH_DSP)
#define PATH_NAME "dsp"
#else
#define PATH_NAME "plain C"
#endif

#define MAX_LEN 4096U
#define CANARY_WORDS 8U
#define CANARY 0xA5A5A5A5U

extern void regression_console_init(void);

static uint32_t natural[2U * MAX_LEN + CANARY_WORDS];
static uint32_t reversed[2U * MAX_LEN + CANARY_WORDS];
static unsigned cases, failures;

static uint32_t fnv1a(const void *data, uint32_t bytes)
{
    const uint8_t *p = data;
    uint32_t hash = 2166136261U;
    for (uint32_t i = 0; i < bytes; ++i)
        hash = (hash ^ p[i]) * 16777619U;
    return hash;
}

static uint32_t bit_reverse(uint32_t i, uint32_t len)
{
    uint32_t r = 0;
    for (uint32_t bit = 1; bit < len; bit <<= 1)
        r = (r << 1) | ((i & bit) != 0U);
    return r;
}

static int canaries_intact(const uint8_t *end)
{
    for (unsigned i = 0; i < CANARY_WORDS; ++i)
    {
        uint32_t word;
        memcpy(&word, end + 4U * i, sizeof(word));
        if (word != CANARY)
            return 0;
    }
    return 1;
}

static void fill_canaries(uint8_t *end)
{
    for (unsigned i = 0; i < CANARY_WORDS; ++i)
    {
        const uint32_t word = CANARY;
        memcpy(end + 4U * i, &word, sizeof(word));
    }
}

#define DEFINE_RUN(TYPE, ELEM)                                                                              \
    static void run_##TYPE(uint32_t len, uint8_t inverse)                                                  \
    {                                                                                                      \
        arm_cfft_radix2_instance_##TYPE S;                                                                 \
        ELEM *const a = (ELEM *)natural, *const b = (ELEM *)reversed;                                      \
        const char *dir = inverse ? "inverse" : "forward";                                                 \
        int ok = 1;                                                                                        \
        for (uint32_t i = 0; i < 2U * len; ++i)                                                            \
        {                                                                                                  \
            const uint32_t r = ((i + len) * 2654435761U) >> 7;                                             \
            a[i] = (ELEM)((int32_t)(r & ((1U << (8U * sizeof(ELEM) - 3U)) - 1U)) -                          \
                          (int32_t)(1U << (8U * sizeof(ELEM) - 4U)));                                       \
            b[i] = a[i];                                                                                   \
        }                                                                                                  \
        fill_canaries((uint8_t *)&a[2U * len]);                                                            \
        fill_canaries((uint8_t *)&b[2U * len]);                                                            \
        if (arm_cfft_radix2_init_##TYPE(&S, (uint16_t)len, inverse, 1) != ARM_MATH_SUCCESS)               \
        {                                                                                                  \
            ++cases;                                                                                       \
            ++failures;                                                                                    \
            printf("FAIL: " #TYPE " %s len %u init\n", dir, (unsigned)len);                                \
            return;                                                                                        \
        }                                                                                                  \
        arm_cfft_radix2_##TYPE(&S, a);                                                                     \
        if (arm_cfft_radix2_init_##TYPE(&S, (uint16_t)len, inverse, 0) != ARM_MATH_SUCCESS ||             \
            S.bitReverseFlag != 0U)                                                                        \
        {                                                                                                  \
            ++cases;                                                                                       \
            ++failures;                                                                                    \
            printf("FAIL: " #TYPE " %s len %u init\n", dir, (unsigned)len);                                \
            return;                                                                                        \
        }                                                                                                  \
        arm_cfft_radix2_##TYPE(&S, b);                                                                     \
        ++cases;                                                                                           \
        if (!canaries_intact((const uint8_t *)&a[2U * len]) || !canaries_intact((const uint8_t *)&b[2U * len])) \
        {                                                                                                  \
            ++failures;                                                                                    \
            printf("FAIL: " #TYPE " %s len %u wrote past the buffer\n", dir, (unsigned)len);               \
            return;                                                                                        \
        }                                                                                                  \
        for (uint32_t i = 0; i < len && ok; ++i)                                                           \
        {                                                                                                  \
            const uint32_t r = bit_reverse(i, len);                                                        \
            ok = b[2U * i] == a[2U * r] && b[2U * i + 1U] == a[2U * r + 1U];                               \
        }                                                                                                  \
        printf("CASE: " #TYPE " %s len %u flag1 0x%08lx flag0 0x%08lx\n", dir, (unsigned)len,              \
               (unsigned long)fnv1a(a, 2U * len * sizeof(ELEM)),                                           \
               (unsigned long)fnv1a(b, 2U * len * sizeof(ELEM)));                                          \
        if (!ok)                                                                                           \
        {                                                                                                  \
            ++failures;                                                                                    \
            printf("FAIL: " #TYPE " %s len %u bitReverseFlag 0 output is not in bit-reversed order\n",     \
                   dir, (unsigned)len);                                                                    \
        }                                                                                                  \
    }

DEFINE_RUN(q15, q15_t)
DEFINE_RUN(q31, q31_t)

int main(void)
{
    regression_console_init();
    for (uint32_t len = 16U; len <= MAX_LEN; len <<= 1)
        for (uint8_t inverse = 0; inverse < 2U; ++inverse)
        {
            run_q15(len, inverse);
            run_q31(len, inverse);
        }
    if (failures == 0)
        printf("PASS: %u radix-2 bitReverseFlag cases (%s)\n", cases, PATH_NAME);
    else
        printf("FAIL: %u of %u radix-2 bitReverseFlag cases (%s)\n", failures, cases, PATH_NAME);
    return failures != 0;
}
