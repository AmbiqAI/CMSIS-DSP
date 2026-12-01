/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the look-ahead coefficients
 * arm_biquad_cascade_df1_mve_init_f16 stores for the Helium kernel, 96 words
 * per stage. The init computed them in float32, where the compiler chooses
 * which products and sums are fused or reordered; it now evaluates them in
 * double in program order and rounds each once to float16.
 *
 * The coefficient sets, the init calls and the expected words come from
 * run_mve_biquad_df1_f16_init_coeffs.py. Each call initializes 0-4 stages.
 * After every call:
 *   - every word of every stage equals the expected one bit for bit (any
 *     NaN where a NaN is expected);
 *   - the instance holds numStages, the modified coefficients and the state;
 *   - the 4 * numStages state words are zero;
 *   - the input coefficients are unchanged;
 *   - nothing else was written: the stages after numStages, the guard stages
 *     around the modified coefficients and the guard words around the state
 *     keep their fill.
 * Every failing set is reported and the run continues.
 */
#include "ARMCM55.h"
#include "dsp/filtering_functions_f16.h"
#include "regression_checks.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(ARM_MATH_MVE_FLOAT16) || defined(ARM_MATH_AUTOVECTORIZE)
#error The image must build the Helium float16 path.
#endif

typedef struct {
    uint16_t first; /* set in BQI_IN */
    uint8_t stages;
} bqi_call_t;

#include "biquad_df1_f16_init_cases.h"

extern void regression_console_init(void);

#define NAME "arm_biquad_cascade_df1_mve_init_f16"
#define GUARD 8U
#define CANARY 0x5A
#define COEF_WORDS (5U * BQI_MAX_STAGES)
#define STATE_WORDS (4U * BQI_MAX_STAGES)
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

_Static_assert(sizeof(arm_biquad_mod_coef_f16) == BQI_WORDS * sizeof(uint16_t), "one stage is 96 float16 words");

static arm_biquad_casd_df1_inst_f16 inst;
static __attribute__((aligned(16))) float16_t coef[COEF_WORDS], state[GUARD + STATE_WORDS + GUARD];
static __attribute__((aligned(16))) arm_biquad_mod_coef_f16 mod[1U + BQI_MAX_STAGES + 1U];
static unsigned long words_differing, largest_distance;

static void fault_report(const char *name)
{
    printf("FAIL: %s in %s (%s)\n", name, NAME, BQI_IMAGE);
    exit(1);
}
void HardFault_Handler(void) { fault_report("HardFault"); }
void MemManage_Handler(void) { fault_report("MemManage"); }
void BusFault_Handler(void) { fault_report("BusFault"); }
void UsageFault_Handler(void) { fault_report("UsageFault"); }

static int is_nan(uint16_t bits)
{
    return (bits & 0x7C00U) == 0x7C00U && (bits & 0x03FFU) != 0U;
}

static int is_finite(uint16_t bits)
{
    return !regression_nonfinite_f16(&bits);
}

/* Adjacent finite float16 values are one apart. */
static long ordered(uint16_t bits)
{
    const long magnitude = (long)(bits & 0x7FFFU);
    return (bits & 0x8000U) != 0U ? -magnitude : magnitude;
}

static int all_canary(const void *base, size_t bytes)
{
    const unsigned char *p = (const unsigned char *)base;
    for (size_t i = 0; i < bytes; i++) {
        if (p[i] != CANARY) {
            return 0;
        }
    }
    return 1;
}

static const char *class_name(unsigned set)
{
    return BQI_CLASS[set] < COUNT(BQI_CLASS_NAMES) ? BQI_CLASS_NAMES[BQI_CLASS[set]] : "?";
}

/* Returns 0 when the stage holds the expected words of the set. */
static int stage_differs(unsigned set, const arm_biquad_mod_coef_f16 *stage)
{
    uint16_t got[BQI_WORDS];
    unsigned differing = 0, first = 0, classes = 0;
    unsigned long distance = 0;

    memcpy(got, stage, sizeof(got));
    for (unsigned w = 0; w < BQI_WORDS; w++) {
        const uint16_t want = BQI_WANT[set][w];
        if (is_nan(want) ? is_nan(got[w]) : got[w] == want) {
            continue;
        }
        if (differing++ == 0U) {
            first = w;
        }
        if (is_finite(want) && is_finite(got[w])) {
            const long d = ordered(got[w]) - ordered(want);
            if ((unsigned long)(d < 0 ? -d : d) > distance) {
                distance = (unsigned long)(d < 0 ? -d : d);
            }
        } else {
            classes++;
        }
    }
    if (differing == 0U) {
        return 0;
    }
    words_differing += differing;
    if (distance > largest_distance) {
        largest_distance = distance;
    }
    printf("FAIL: %s class=%s set=%u %s: %u of %u words differ, %u in infinity or NaN, largest distance %lu; "
           "coeffs[%u][%u] is 0x%04X, expected 0x%04X\n",
           NAME, class_name(set), set, classes != 0U ? "class" : "coef", differing, (unsigned)BQI_WORDS, classes,
           distance, first / BQI_ROWS, first % BQI_ROWS, got[first], BQI_WANT[set][first]);
    return 1;
}

/* Returns the number of sets of the call that failed. */
static unsigned run_call(unsigned index)
{
    const bqi_call_t *call = &BQI_CALLS[index];
    const unsigned n = call->stages;
    const char *broken = NULL;
    unsigned failed = 0;

    if (n > BQI_MAX_STAGES || (size_t)call->first + n > BQI_SETS) {
        printf("FAIL: %s call=%u invalid: out of range\n", NAME, index);
        return n == 0U ? 1U : n;
    }
    memset(coef, CANARY, sizeof(coef));
    memcpy(coef, BQI_IN[call->first], (size_t)n * sizeof(BQI_IN[0]));
    memset(mod, CANARY, sizeof(mod));
    memset(state, CANARY, sizeof(state));
    memset(&inst, CANARY, sizeof(inst));

    arm_biquad_cascade_df1_mve_init_f16(&inst, (uint8_t)n, coef, &mod[1], &state[GUARD]);

    if (inst.numStages != n || inst.pCoeffs != (const float16_t *)&mod[1] || inst.pState != &state[GUARD]) {
        broken = "instance: numStages, pCoeffs or pState is not what the call gave";
    } else if (memcmp(coef, BQI_IN[call->first], (size_t)n * sizeof(BQI_IN[0])) != 0
               || !all_canary(&coef[5U * n], (COEF_WORDS - 5U * n) * sizeof(float16_t))) {
        broken = "input: the coefficients changed";
    } else if (!all_canary(&mod[0], sizeof(mod[0]))
               || !all_canary(&mod[1U + n], (BQI_MAX_STAGES - n + 1U) * sizeof(mod[0]))
               || !all_canary(state, GUARD * sizeof(float16_t))
               || !all_canary(&state[GUARD + 4U * n], (STATE_WORDS - 4U * n + GUARD) * sizeof(float16_t))) {
        broken = "guard: a write outside the stages or the state of the call";
    } else {
        for (unsigned i = 0; i < 4U * n; i++) {
            uint16_t bits;
            memcpy(&bits, &state[GUARD + i], sizeof(bits));
            if (bits != 0U) {
                broken = "state: a state word is not zero";
            }
        }
    }
    if (broken != NULL) {
        printf("FAIL: %s call=%u first=%u stages=%u %s\n", NAME, index, call->first, n, broken);
        return n == 0U ? 1U : n;
    }
    for (unsigned s = 0; s < n; s++) {
        failed += (unsigned)stage_differs(call->first + s, &mod[1U + s]);
    }
    return failed;
}

int main(void)
{
    unsigned failed = 0, covered = 0;
    regression_console_init();
    for (unsigned i = 0; i < COUNT(BQI_CALLS); i++) {
        failed += run_call(i);
        covered += BQI_CALLS[i].stages;
    }
    if (covered != BQI_SETS) {
        printf("FAIL: %s the calls cover %u of %u sets\n", NAME, covered, (unsigned)BQI_SETS);
        return 1;
    }
    if (failed != 0U) {
        printf("FAIL: %s %u of %u sets, %lu words, largest distance %lu\n", NAME, failed, (unsigned)BQI_SETS,
               words_differing, largest_distance);
        return 1;
    }
    printf("PASS: %u biquad DF1 f16 init coefficient sets (%s)\n", (unsigned)BQI_SETS, BQI_IMAGE);
    return 0;
}
