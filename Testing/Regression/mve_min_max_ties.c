/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the MVE arm_min, arm_max, arm_absmin and arm_absmax
 * kernels for Q7, Q15 and Q31 return the extreme value and the index of its
 * first occurrence, as the scalar paths do, and take |INT_MIN| as INT_MAX
 * (saturated, as the scalar paths' __QSUB does).
 *
 * The Helium min and max kernels updated each lane on equality (vcmpleq,
 * vcmpgeq), so each lane kept the last occurrence of its extreme and the
 * index across lanes was neither the first nor the last overall; the absmin
 * kernels did the same and took the absolute value with vabsq, which leaves
 * INT_MIN negative, so INT_MIN was returned as the smallest magnitude. The
 * min, max and absmax kernels with a per-lane index array left it
 * uninitialised for a lane that never stored an index; the stack is filled
 * with a nonzero pattern before each call so that such a read shows.
 *
 * Cases and expected results come from run_mve_min_max_ties.py: lengths 1-40
 * and around 64, 128 and 256 (and 512 and 768 for Q7, whose kernels split
 * the block), each with blocks of one repeated value, blocks drawn from seven
 * values including both extremes, and blocks of only the extremes. A failing
 * kernel is reported once and the run continues with the next one.
 */
#include "ARMCM55.h"
#include "dsp/statistics_functions.h"
#include <stdio.h>

#include "min_max_ties_cases.h"

extern void regression_console_init(void);

static unsigned cases;
static unsigned failed_kernels;

/* Leaves a nonzero pattern where the kernel's frame will be, so a read of an
 * uninitialised index array returns an index beyond the block. */
static void __attribute__((noinline)) scribble_stack(void)
{
    volatile uint8_t pattern[512];
    for (unsigned i = 0; i < sizeof(pattern); i++) {
        pattern[i] = 0xA5u;
    }
}

#define CHECK_KERNEL(fn, slot, suffix, ctype)                                                       \
    do {                                                                                            \
        for (unsigned c = 0; c < sizeof(TIES_CASES_##suffix) / sizeof(TIES_CASES_##suffix[0]); c++) { \
            const ties_case_##suffix *k = &TIES_CASES_##suffix[c];                                  \
            ctype value = (ctype)0x5A;                                                              \
            uint32_t index = 0xA5A5A5A5u;                                                           \
            scribble_stack();                                                                       \
            fn(&TIES_POOL_##suffix[k->offset], k->length, &value, &index);                          \
            if (value != k->value[slot] || index != k->index[slot]) {                               \
                printf("FAIL: " #fn " length %u case %u: got %ld at %lu, expected %ld at %lu\n",    \
                       (unsigned)k->length, c, (long)value, (unsigned long)index,                   \
                       (long)k->value[slot], (unsigned long)k->index[slot]);                        \
                failed_kernels++;                                                                   \
                break;                                                                              \
            }                                                                                       \
            cases++;                                                                                \
        }                                                                                           \
    } while (0)

#define CHECK_TYPE(suffix, ctype)                                \
    do {                                                         \
        CHECK_KERNEL(arm_min_##suffix, 0, suffix, ctype);        \
        CHECK_KERNEL(arm_max_##suffix, 1, suffix, ctype);        \
        CHECK_KERNEL(arm_absmin_##suffix, 2, suffix, ctype);     \
        CHECK_KERNEL(arm_absmax_##suffix, 3, suffix, ctype);     \
    } while (0)

int main(void)
{
    regression_console_init();
    CHECK_TYPE(q7, q7_t);
    CHECK_TYPE(q15, q15_t);
    CHECK_TYPE(q31, q31_t);
    if (failed_kernels) {
        printf("FAIL: %u of 12 kernels\n", failed_kernels);
        return 1;
    }
    printf("PASS: %u MVE min/max tie cases\n", cases);
    return 0;
}
