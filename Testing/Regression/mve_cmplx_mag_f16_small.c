/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression for the small and large magnitudes of
 * arm_cmplx_mag_f16. Built for Helium and for the plain C path; both images
 * must pass.
 *
 * The Helium kernel squares its estimate of 1/sqrt(sum), which left the
 * float16 range for a magnitude under 3.7e-3: the result was 0 or +inf. For a
 * sum of squares beyond the float16 range its loop returned NaN, where the
 * plain C path returns +inf.
 *
 * Each sweep of run_mve_cmplx_mag_f16_small.py (every finite float16
 * magnitude, with a zero imaginary part and with two equal parts)
 * runs twice: in blocks of whole vectors, so that every input meets the
 * Helium loop, and in blocks of 7, which the Helium kernel sends through its
 * predicated tail. The cases are the edges and blocks of every remainder.
 *
 * The runner computes, in exact arithmetic, the intervals of float16 values
 * that are a right result: for each float16 sum of the two squares a path may
 * form, its square root within the relative error of Arm's ComplexTestsF16,
 * or +inf for a sum beyond the float16 range.
 * An output is right only inside one of them. A table holds the first
 * interval of each input and, sorted by input, the further ones. Before the
 * kernel runs, the image tries its check on the runner's probes: the ends of
 * intervals, the values next to them and the gaps between two intervals.
 * Float16 values are handled as bits and compared as integers; an output is
 * preset to a NaN, which no interval holds, so a lane that is not written
 * fails.
 */
#include "ARMCM55.h"
#include "dsp/complex_math_functions_f16.h"
#include <stdio.h>
#include <string.h>

#include "cmplx_mag_f16_cases.h"

#define CANARY 0x5A5AU
#define UNWRITTEN 0x7E00U
#define REPORT_LIMIT 20U
#define TAIL_BLOCK 7U

#if defined(ARM_MATH_MVE_FLOAT16)
#define IMAGE "helium"
#else
#define IMAGE "scalar"
#endif

extern void regression_console_init(void);

static uint16_t in16[2U * CM16_MAX_N], out16[CM16_MAX_N + 1U];
/* The table and the rows of the inputs in in16. */
static const cm16_table_t *want_table;
static uint32_t want_row[CM16_MAX_N];
static unsigned reported;

/* Whether the output bits are inside one of the intervals of a table row. */
static int accepted(const cm16_table_t *t, uint32_t row, uint16_t value)
{
    uint32_t lo = 0, hi = t->extras;
    if (row >= t->rows) {
        return 0;
    }
    if (value >= t->first[row].low && value <= t->first[row].high) {
        return 1;
    }
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2U;
        if (t->extra[mid].row < row) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    for (; lo < t->extras && t->extra[lo].row == row; lo++) {
        if (value >= t->extra[lo].low && value <= t->extra[lo].high) {
            return 1;
        }
    }
    return 0;
}

/* The check itself, on values the runner knows the verdict of. */
static unsigned run_probes(void)
{
    unsigned wrong = 0;
    for (uint32_t i = 0; i < sizeof(CM16_PROBES) / sizeof(CM16_PROBES[0]); i++) {
        const cm16_probe_t *p = &CM16_PROBES[i];
        if (accepted(&CM16_TABLES[p->table], p->row, p->value) != (int)p->accepted) {
            printf("  probe: table %u row %u value 0x%04X should be %s\n", (unsigned)p->table, (unsigned)p->row,
                   (unsigned)p->value, p->accepted ? "accepted" : "refused");
            wrong++;
        }
    }
    return wrong;
}

/* The kernel on the n complex values of in16; returns the number of the
 * first n_check outputs outside the intervals of their rows. */
static unsigned check_block(const char *name, uint32_t n, uint32_t n_check)
{
    unsigned failed = 0;
    for (uint32_t i = 0; i < n; i++) {
        out16[i] = UNWRITTEN;
    }
    out16[n] = CANARY;
    arm_cmplx_mag_f16((const float16_t *)(const void *)in16, (float16_t *)(void *)out16, n);
    for (uint32_t i = 0; i < n_check; i++) {
        if (!accepted(want_table, want_row[i], out16[i])) {
            if (reported++ < REPORT_LIMIT) {
                const cm16_bounds_t *b = &want_table->first[want_row[i]];
                printf("  %s [%u] (0x%04X, 0x%04X): expected 0x%04X to 0x%04X or a further interval of the row, "
                       "got 0x%04X\n", name, (unsigned)i, (unsigned)in16[2U * i], (unsigned)in16[2U * i + 1U],
                       (unsigned)b->low, (unsigned)b->high, (unsigned)out16[i]);
            }
            failed++;
        }
    }
    if (out16[n] != CANARY) {
        printf("  %s: canary overwritten\n", name);
        failed++;
    }
    return failed;
}

static void run_cases(unsigned *cases_failed, unsigned *elements_failed)
{
    for (uint32_t c = 0; c < CM16_CASE_COUNT; c++) {
        const cm16_case_t *t = &CM16_CASES[c];
        unsigned f;
        memcpy(in16, &CM16_IN[2U * t->offset], 2U * t->n * sizeof(uint16_t));
        want_table = &CM16_TABLES[0];
        for (uint32_t i = 0; i < t->n; i++) {
            want_row[i] = t->offset + i;
        }
        f = check_block(t->name, t->n, t->n);
        if (f != 0U) {
            printf("  case %s: %u mismatches\n", t->name, f);
            (*cases_failed)++;
        }
        *elements_failed += f;
    }
}

/* Input v of sweep k: the magnitude with bit pattern v as the real part, and
 * 0 or the same magnitude as the imaginary part, with every sign. */
static void sweep_input(uint32_t k, uint32_t v, uint32_t lane)
{
    in16[2U * lane] = (uint16_t)(v | ((v & 1U) << 15));
    in16[2U * lane + 1U] = (uint16_t)(k == 0U ? 0U : (v | ((v & 2U) << 14)));
    want_row[lane] = v;
}

/* Blocks of the given lengths over the whole sweep. A last block is padded
 * to a whole length with its last input; the padding is not counted. */
static unsigned sweep(uint32_t k, const uint32_t *lengths, uint32_t count, const char *name)
{
    const uint32_t total = CM16_TABLES[1U + k].rows;
    unsigned failed = 0;
    uint32_t v = 0, turn = 0;
    want_table = &CM16_TABLES[1U + k];
    while (v < total) {
        const uint32_t n = lengths[turn++ % count];
        const uint32_t real = n < total - v ? n : total - v;
        for (uint32_t i = 0; i < n; i++) {
            sweep_input(k, v + (i < real ? i : real - 1U), i);
        }
        failed += check_block(name, n, real);
        v += real;
    }
    return failed;
}

int main(void)
{
    static const uint32_t vectors[] = {8, 16, 24, 248}, tail[] = {TAIL_BLOCK};
    unsigned cases_failed = 0, elements_failed = 0, sweep_failed = 0, probes_wrong;
    uint32_t sweep_inputs = 0;
    regression_console_init();
    probes_wrong = run_probes();
    run_cases(&cases_failed, &elements_failed);
    for (uint32_t k = 0; k < CM16_SWEEP_COUNT; k++) {
        sweep_failed += sweep(k, vectors, sizeof(vectors) / sizeof(vectors[0]), "sweep, whole vectors");
        sweep_failed += sweep(k, tail, 1, "sweep, blocks of 7");
        sweep_inputs += 2U * CM16_TABLES[1U + k].rows;
    }
    if (probes_wrong != 0U) {
        printf("FAIL: the check gives the wrong verdict on %u of %u probes\n", probes_wrong,
               (unsigned)(sizeof(CM16_PROBES) / sizeof(CM16_PROBES[0])));
    } else if (elements_failed + sweep_failed != 0U) {
        printf("FAIL: arm_cmplx_mag_f16 %u of %u cases (%u elements), %u of %u sweep inputs\n", cases_failed,
               (unsigned)CM16_CASE_COUNT, elements_failed, sweep_failed, (unsigned)sweep_inputs);
    } else {
        printf("PASS: %u complex magnitude cases, %u sweep inputs (" IMAGE ")\n", (unsigned)CM16_CASE_COUNT,
               (unsigned)sweep_inputs);
    }
    return 0;
}
