/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dsp/filtering_functions.h"
#include <stdio.h>

#if defined(ARM_MATH_DSP) != LATTICE_EXPECT_DSP
#error Unexpected DSP extension setting
#endif
#if defined(ARM_MATH_LOOPUNROLL) != LATTICE_EXPECT_UNROLL
#error Unexpected loop unrolling setting
#endif

#define MAX_STAGES 9U
#define MAX_BLOCK 7U
#define CALLS 3U
#define GUARD 4U

/* Offsets into the type's data array: k[stages], v[stages + 1], the initial
 * state[stages + block], x[CALLS * block], y[CALLS * block] and the state
 * after each call, CALLS * (stages + block). */
typedef struct {
    uint16_t stages, block;
    uint32_t data;
} lattice_case_t;

#include "iir_lattice_cases.h"

extern void regression_console_init(void);

#define CHECK_CASES(T, CASES, COUNT, DATA, GUARD_VALUE, INIT, RUN)                                 \
    do {                                                                                           \
        for (unsigned i = 0; i < (COUNT); ++i) {                                                   \
            const lattice_case_t *c = &(CASES)[i];                                                 \
            const unsigned ns = c->stages, bs = c->block, len = ns + bs;                           \
            const T##_t *d = &(DATA)[c->data];                                                     \
            const T##_t *x = d + ns + ns + 1U + len, *y = x + CALLS * bs, *st = y + CALLS * bs;    \
            T##_t k[MAX_STAGES], v[MAX_STAGES + 1U], state[MAX_STAGES + MAX_BLOCK + GUARD];        \
            T##_t out[MAX_BLOCK + GUARD];                                                          \
            arm_iir_lattice_instance_##T s;                                                        \
            int bad = 0;                                                                           \
            for (unsigned j = 0; j < ns; ++j) k[j] = d[j];                                         \
            for (unsigned j = 0; j <= ns; ++j) v[j] = d[ns + j];                                   \
            INIT(&s, (uint16_t)ns, k, v, state, bs);                                               \
            for (unsigned j = 0; j < len; ++j) state[j] = d[ns + ns + 1U + j];                     \
            for (unsigned j = len; j < len + GUARD; ++j) state[j] = (GUARD_VALUE);                 \
            for (unsigned n = 0; n < CALLS && !bad; ++n) {                                         \
                for (unsigned j = 0; j < bs + GUARD; ++j) out[j] = (GUARD_VALUE);                  \
                RUN(&s, x + n * bs, out, bs);                                                      \
                for (unsigned j = 0; j < bs + GUARD && !bad; ++j) {                                \
                    long e = j < bs ? (long)y[n * bs + j] : (long)(GUARD_VALUE);                   \
                    if ((long)out[j] != e) {                                                       \
                        printf("FAIL: " #T " case=%u stages=%u block=%u call=%u out=%u got=%ld "   \
                               "expected=%ld\n", i, ns, bs, n, j, (long)out[j], e);                \
                        bad = 1;                                                                   \
                    }                                                                              \
                }                                                                                  \
                for (unsigned j = 0; j < len + GUARD && !bad; ++j) {                               \
                    long e = j < len ? (long)st[n * len + j] : (long)(GUARD_VALUE);                \
                    if ((long)state[j] != e) {                                                     \
                        printf("FAIL: " #T " case=%u stages=%u block=%u call=%u state=%u got=%ld " \
                               "expected=%ld\n", i, ns, bs, n, j, (long)state[j], e);              \
                        bad = 1;                                                                   \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
            failed += (unsigned)bad;                                                               \
        }                                                                                          \
    } while (0)

int main(void)
{
    unsigned failed = 0;
    regression_console_init();
    CHECK_CASES(q15, Q15_CASES, Q15_CASE_COUNT, Q15_DATA, (q15_t)0x5a5a,
                arm_iir_lattice_init_q15, arm_iir_lattice_q15);
    CHECK_CASES(q31, Q31_CASES, Q31_CASE_COUNT, Q31_DATA, (q31_t)0x5a5a5a5a,
                arm_iir_lattice_init_q31, arm_iir_lattice_q31);
    if (failed) printf("FAIL: %u IIR lattice cases (%s)\n", failed, LATTICE_IMAGE);
    else printf("PASS: %u q15 and %u q31 IIR lattice cases, %u calls each (%s)\n",
                (unsigned)Q15_CASE_COUNT, (unsigned)Q31_CASE_COUNT, CALLS, LATTICE_IMAGE);
    return 0;
}
