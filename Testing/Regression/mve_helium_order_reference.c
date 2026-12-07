/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Cortex-M55 regression: the plain C sources of Testing/hct/host_reference/helium_order give the bits of the
 * Helium kernels they stand for.
 *
 * helia-core-tester records the cortex-m55 goldens of these kernels on the host from those sources. Here each
 * one is linked next to its Helium kernel under the name helium_order_<kernel>, both run on the same random
 * inputs, and every output element must have the same bits.
 */
#include "ARMCM55.h"
#include "dsp/complex_math_functions.h"
#include "dsp/filtering_functions.h"
#include "dsp/matrix_functions.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(ARM_MATH_MVEF) || defined(ARM_MATH_AUTOVECTORIZE)
#error This regression requires the handwritten MVE floating-point kernels.
#endif

extern void regression_console_init(void);
extern void helium_order_arm_cmplx_mult_cmplx_f32(const float32_t *pSrcA, const float32_t *pSrcB,
                                                  float32_t *pDst, uint32_t numSamples);
extern void helium_order_arm_mat_vec_mult_f32(const arm_matrix_instance_f32 *pSrcMat, const float32_t *pVec,
                                              float32_t *pDst);
extern arm_status helium_order_arm_mat_cmplx_mult_f32(const arm_matrix_instance_f32 *pSrcA,
                                                      const arm_matrix_instance_f32 *pSrcB,
                                                      arm_matrix_instance_f32 *pDst);
extern void helium_order_arm_biquad_cascade_df1_f32(const arm_biquad_casd_df1_inst_f32 *S, const float32_t *pSrc,
                                                    float32_t *pDst, uint32_t blockSize);

#define MAX_DIM 17U
#define MAX_SAMPLES 255U
#define MAX_STAGES 8U
/* Two floats of slack: the Helium complex matrix product reads that far past an odd-width row. */
#define MATRIX_FLOATS (2U * MAX_DIM * MAX_DIM + 2U)
#define CANARY_BITS 0x5A5A5A5AU
#define SEEDS 3U
/* One more pass on inputs so small that every product is +0 or -0: the outputs are then sums of signed zeros. */
#define TINY_PASSES 1U
#define SHOWN 4U

static float32_t in_a[MATRIX_FLOATS];
static float32_t in_b[MATRIX_FLOATS];
/* One canary word on each side of the output. */
static float32_t out_kernel[2U * MAX_DIM * MAX_DIM + 2U];
static float32_t out_model[2U * MAX_DIM * MAX_DIM + 2U];
static float32_t coefs[5U * MAX_STAGES];
static arm_biquad_mod_coef_f32 coefs_mod[MAX_STAGES];
/* One canary word after the state. */
static float32_t state_kernel[4U * MAX_STAGES + 1U];
static float32_t state_model[4U * MAX_STAGES + 1U];
static uint32_t rng_state = 0x1234ABCDU;
static uint32_t lowest_exponent = 127U - 12U;
static unsigned source_order_calls;

typedef struct
{
    const char *name;
    unsigned cases;
    unsigned failed_cases;
    unsigned elements;
    unsigned failed_elements;
} tally_t;

/* The models reach the plain C kernel for 1x1 only, which no case here asks for. */
arm_status arm_mat_cmplx_mult_f32_source_order(const arm_matrix_instance_f32 *pSrcA,
                                               const arm_matrix_instance_f32 *pSrcB,
                                               arm_matrix_instance_f32 *pDst)
{
    (void)pSrcA;
    (void)pSrcB;
    (void)pDst;
    source_order_calls++;
    return ARM_MATH_TEST_FAILURE;
}

static uint32_t next_u32(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float32_t random_float(uint32_t lowest, uint32_t span)
{
    const uint32_t r = next_u32();
    const uint32_t bits = (r & 0x80000000U) | ((lowest + ((r >> 23) & 0xFFU) % span) << 23) | (r & 0x007FFFFFU);
    float32_t value;

    memcpy(&value, &bits, sizeof value);
    return value;
}

/* A normal float of either sign with an exponent in a range of 25, [-12, 12] unless a pass moves it: sums of
   such products cancel and round. */
static float32_t next_float(void)
{
    return random_float(lowest_exponent, 25U);
}

/* Exponents [-8, -2] keep every coefficient below 0.5 in magnitude, so that every stage is stable; the tiny pass
   draws them as it draws the inputs. */
static float32_t next_coef(void)
{
    return (lowest_exponent == 127U - 12U) ? random_float(127U - 8U, 7U) : next_float();
}

static uint32_t bits_of(const float32_t *value)
{
    uint32_t bits;

    memcpy(&bits, value, sizeof bits);
    return bits;
}

static void fill(float32_t *buffer, unsigned count)
{
    unsigned i;

    memset(buffer, 0, MATRIX_FLOATS * sizeof *buffer);
    for (i = 0U; i < count; i++)
    {
        buffer[i] = next_float();
    }
}

static void arm_outputs(unsigned count)
{
    const uint32_t canary = CANARY_BITS;
    unsigned i;

    for (i = 0U; i < count + 2U; i++)
    {
        memcpy(&out_kernel[i], &canary, sizeof canary);
        memcpy(&out_model[i], &canary, sizeof canary);
    }
}

/* Compares count output words and the canaries around them. */
static void judge(tally_t *tally, unsigned count, unsigned d0, unsigned d1, unsigned d2)
{
    unsigned i, wrong = 0U;

    if (bits_of(&out_kernel[0]) != CANARY_BITS || bits_of(&out_kernel[count + 1U]) != CANARY_BITS ||
        bits_of(&out_model[0]) != CANARY_BITS || bits_of(&out_model[count + 1U]) != CANARY_BITS)
    {
        printf("FAIL: %s %ux%ux%u wrote outside its output\n", tally->name, d0, d1, d2);
        wrong = count;
    }
    for (i = 1U; i <= count && wrong < count; i++)
    {
        if (bits_of(&out_kernel[i]) != bits_of(&out_model[i]))
        {
            if (tally->failed_elements + wrong < SHOWN)
            {
                printf("  %s %ux%ux%u [%u] helium 0x%08lX model 0x%08lX\n", tally->name, d0, d1, d2, i - 1U,
                       (unsigned long)bits_of(&out_kernel[i]), (unsigned long)bits_of(&out_model[i]));
            }
            wrong++;
        }
    }
    tally->cases++;
    tally->elements += count;
    tally->failed_elements += wrong;
    tally->failed_cases += (wrong != 0U) ? 1U : 0U;
}

static void cmplx_mult_cmplx(tally_t *tally, unsigned n)
{
    fill(in_a, 2U * n);
    fill(in_b, 2U * n);
    arm_outputs(2U * n);
    arm_cmplx_mult_cmplx_f32(in_a, in_b, &out_kernel[1], n);
    helium_order_arm_cmplx_mult_cmplx_f32(in_a, in_b, &out_model[1], n);
    judge(tally, 2U * n, n, 0U, 0U);
}

static void mat_vec_mult(tally_t *tally, unsigned rows, unsigned cols)
{
    arm_matrix_instance_f32 matrix = {(uint16_t)rows, (uint16_t)cols, in_a};

    fill(in_a, rows * cols);
    fill(in_b, cols);
    arm_outputs(rows);
    arm_mat_vec_mult_f32(&matrix, in_b, &out_kernel[1]);
    helium_order_arm_mat_vec_mult_f32(&matrix, in_b, &out_model[1]);
    judge(tally, rows, rows, cols, 0U);
}

static void mat_cmplx_mult(tally_t *tally, unsigned rows_a, unsigned cols_a, unsigned cols_b)
{
    arm_matrix_instance_f32 a = {(uint16_t)rows_a, (uint16_t)cols_a, in_a};
    arm_matrix_instance_f32 b = {(uint16_t)cols_a, (uint16_t)cols_b, in_b};
    arm_matrix_instance_f32 from_kernel = {(uint16_t)rows_a, (uint16_t)cols_b, &out_kernel[1]};
    arm_matrix_instance_f32 from_model = {(uint16_t)rows_a, (uint16_t)cols_b, &out_model[1]};

    fill(in_a, 2U * rows_a * cols_a);
    fill(in_b, 2U * cols_a * cols_b);
    arm_outputs(2U * rows_a * cols_b);
    if (arm_mat_cmplx_mult_f32(&a, &b, &from_kernel) != ARM_MATH_SUCCESS ||
        helium_order_arm_mat_cmplx_mult_f32(&a, &b, &from_model) != ARM_MATH_SUCCESS)
    {
        const uint32_t other = ~bits_of(&out_kernel[1]);

        printf("FAIL: %s %ux%ux%u status\n", tally->name, rows_a, cols_a, cols_b);
        memcpy(&out_model[1], &other, sizeof other);
    }
    judge(tally, 2U * rows_a * cols_b, rows_a, cols_a, cols_b);
}

/* Compares the outputs, then the final state, as one case. */
static void biquad_cascade_df1(tally_t *tally, unsigned stages, unsigned n)
{
    const uint32_t canary = CANARY_BITS;
    const unsigned failed_before = tally->failed_cases;
    arm_biquad_casd_df1_inst_f32 kernel, model;
    unsigned i, wrong = 0U;

    for (i = 0U; i < 5U * stages; i++)
    {
        coefs[i] = next_coef();
    }
    fill(in_a, n);
    arm_biquad_cascade_df1_mve_init_f32(&kernel, (uint8_t)stages, coefs, coefs_mod, state_kernel);
    model = kernel;
    model.pState = state_model;
#if defined(HELIUM_ORDER_CONTROL_SOURCE_ORDER)
    /* The plain C kernel reads the coefficients as given. */
    model.pCoeffs = coefs;
#endif
    for (i = 0U; i < 4U * stages; i++)
    {
        state_kernel[i] = next_float();
        state_model[i] = state_kernel[i];
    }
    memcpy(&state_kernel[4U * stages], &canary, sizeof canary);
    memcpy(&state_model[4U * stages], &canary, sizeof canary);
    arm_outputs(n);
    arm_biquad_cascade_df1_f32(&kernel, in_a, &out_kernel[1], n);
    helium_order_arm_biquad_cascade_df1_f32(&model, in_a, &out_model[1], n);
    judge(tally, n, stages, n, 0U);
    if (bits_of(&state_kernel[4U * stages]) != CANARY_BITS || bits_of(&state_model[4U * stages]) != CANARY_BITS)
    {
        printf("FAIL: %s %ux%u wrote outside its state\n", tally->name, stages, n);
        wrong = 4U * stages;
    }
    for (i = 0U; i < 4U * stages && wrong < 4U * stages; i++)
    {
        if (bits_of(&state_kernel[i]) != bits_of(&state_model[i]))
        {
            if (tally->failed_elements + wrong < SHOWN)
            {
                printf("  %s %ux%u state[%u] helium 0x%08lX model 0x%08lX\n", tally->name, stages, n, i,
                       (unsigned long)bits_of(&state_kernel[i]), (unsigned long)bits_of(&state_model[i]));
            }
            wrong++;
        }
    }
    tally->elements += 4U * stages;
    tally->failed_elements += wrong;
    tally->failed_cases += (wrong != 0U && tally->failed_cases == failed_before) ? 1U : 0U;
}

int main(void)
{
    static const unsigned lengths[] = {31U, 32U, 33U, 64U, 127U, MAX_SAMPLES};
    static const unsigned shapes[][3] = {{16U, 17U, 9U}, {8U, 9U, 7U}, {9U, 8U, 7U}, {17U, 16U, 17U}, {5U, 15U, 4U}};
    static const unsigned filters[][2] = {{1U, 64U}, {3U, 127U}, {5U, 33U}, {MAX_STAGES, MAX_SAMPLES}};
    tally_t tallies[4] = {{"arm_cmplx_mult_cmplx_f32", 0U, 0U, 0U, 0U},
                          {"arm_mat_vec_mult_f32", 0U, 0U, 0U, 0U},
                          {"arm_mat_cmplx_mult_f32", 0U, 0U, 0U, 0U},
                          {"arm_biquad_cascade_df1_f32", 0U, 0U, 0U, 0U}};
    unsigned seed, i, j, k, failed = 0U, cases = 0U, elements = 0U;

    regression_console_init();
    for (seed = 0U; seed < SEEDS + TINY_PASSES; seed++)
    {
        /* Exponents [-112, -88]: a product is at most 2^-174, far below the smallest subnormal. */
        lowest_exponent = (seed < SEEDS) ? (127U - 12U) : (127U - 112U);
        for (i = 1U; i <= 24U; i++)
        {
            cmplx_mult_cmplx(&tallies[0], i);
        }
        for (i = 0U; i < sizeof lengths / sizeof lengths[0]; i++)
        {
            cmplx_mult_cmplx(&tallies[0], lengths[i]);
        }
        for (i = 1U; i <= 9U; i++)
        {
            for (j = 1U; j <= 13U; j++)
            {
                mat_vec_mult(&tallies[1], i, j);
            }
        }
        mat_vec_mult(&tallies[1], 16U, 17U);
        mat_vec_mult(&tallies[1], 5U, 7U);
        mat_vec_mult(&tallies[1], 17U, 16U);
        for (i = 1U; i <= 6U; i++)
        {
            for (j = 1U; j <= 6U; j++)
            {
                for (k = 1U; k <= 6U; k++)
                {
                    /* 1x1 is scalar code in the Helium kernel and the plain C kernel in the model. */
                    if (i * j * k != 1U)
                    {
                        mat_cmplx_mult(&tallies[2], i, j, k);
                    }
                }
            }
        }
        for (i = 0U; i < sizeof shapes / sizeof shapes[0]; i++)
        {
            mat_cmplx_mult(&tallies[2], shapes[i][0], shapes[i][1], shapes[i][2]);
        }
        for (i = 1U; i <= MAX_STAGES; i++)
        {
            for (j = 1U; j <= 20U; j++)
            {
                biquad_cascade_df1(&tallies[3], i, j);
            }
        }
        for (i = 0U; i < sizeof filters / sizeof filters[0]; i++)
        {
            biquad_cascade_df1(&tallies[3], filters[i][0], filters[i][1]);
        }
    }
    if (source_order_calls != 0U)
    {
        printf("FAIL: the model called the plain C kernel %u times\n", source_order_calls);
        failed = 1U;
    }
    for (i = 0U; i < sizeof tallies / sizeof tallies[0]; i++)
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
        printf("PASS: %u helium-order cases, %u elements\n", cases, elements);
    }
    return (int)failed;
}
