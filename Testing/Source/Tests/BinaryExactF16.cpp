#include "BinaryExactF16.h"
#include <stdio.h>
#include <string.h>
#include "Error.h"

/*
 * Ambiq: arm_mat_cmplx_mult_f16 on inputs whose products and sums are exact, at every remainder of its row and
 * column loops and in its 1x1 to 4x4 routines (AMBIQ_PATCHES.md #TBD). PatternGeneration/BinaryExactF16.py takes
 * the inputs and the references from the model of Regression/run_mve_mat_cmplx_mult_tail.py, which runs the same
 * kernel on Corstone-300 against MPU guards.
 *
 * A configuration row is a call: (rows of A, columns of A, columns of B, offset of A, offset of B). A finite
 * reference needs its bits (a zero of either sign for a zero), an infinite one the same infinity and a NaN one a
 * NaN. In two calls of three, every second row of A starts with an infinity or a NaN, which the rows between
 * them must not pick up.
 *
 * A and B are copied in front of PAD elements of NaN: the Helium kernel multiplied what it read past a row of A
 * by zeroed lanes, so a read past either matrix puts NaN in a finite output. The outputs are preset to a value
 * their reference rejects, and the GUARD elements after them must stay untouched.
 */

#define MAX_ROWS 9U
#define MAX_INNER 9U
#define MAX_COLS 4U
#define PAD 16U
#define GUARD 16U
#define CANARY 0x5A5AU
#define QNAN 0x7E00U

static float16_t aBuf[2U * MAX_ROWS * MAX_INNER + PAD];
static float16_t bBuf[2U * MAX_INNER * MAX_COLS + PAD];
static float16_t dst[2U * MAX_ROWS * MAX_COLS + GUARD];

static uint16_t bitsOf(const float16_t *p)
{
    uint16_t bits;

    memcpy(&bits, p, sizeof(bits));
    return bits;
}

static void setBits(float16_t *p, uint16_t bits)
{
    memcpy(p, &bits, sizeof(bits));
}

/* Read from the bits: -ffast-math may fold isnan() and isinf(). */
static bool isNaN(uint16_t bits)
{
    return (bits & 0x7FFFU) > 0x7C00U;
}

static bool laneRight(uint16_t got, uint16_t expected)
{
    if (isNaN(expected))
    {
        return isNaN(got);
    }
    if ((expected & 0x7FFFU) == 0U)
    {
        return (got & 0x7FFFU) == 0U;
    }
    return got == expected;
}

/* Copies n elements in front of PAD elements of NaN. */
static void place(float16_t *buf, const float16_t *src, uint32_t n)
{
    memcpy(buf, src, n * sizeof(float16_t));
    for (uint32_t i = n; i < n + PAD; i++)
    {
        setBits(&buf[i], QNAN);
    }
}

    void BinaryExactF16::test_mat_cmplx_mult_exact_f16()
    {
        const float16_t *a = inputsA.ptr();
        const float16_t *b = inputsB.ptr();
        const uint32_t *cfg = configs.ptr();
        const float16_t *expected = ref.ptr();
        float16_t *out = output.ptr();
        const unsigned long nbRows = configs.nbSamples() / 5;
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 5 == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 5)
        {
            const uint32_t rows = cfg[0], inner = cfg[1], cols = cfg[2], aOffset = cfg[3], bOffset = cfg[4];
            const uint32_t na = 2U * rows * inner, nb = 2U * inner * cols, n = 2U * rows * cols;
            arm_matrix_instance_f16 ma, mb, md;
            arm_status status;

            ASSERT_TRUE(rows >= 1U && rows <= MAX_ROWS && inner >= 1U && inner <= MAX_INNER && cols >= 1U
                        && cols <= MAX_COLS);
            ASSERT_TRUE(aOffset <= inputsA.nbSamples() && na <= inputsA.nbSamples() - aOffset);
            ASSERT_TRUE(bOffset <= inputsB.nbSamples() && nb <= inputsB.nbSamples() - bOffset);
            ASSERT_TRUE(pos <= ref.nbSamples() && n <= ref.nbSamples() - pos);
            place(aBuf, &a[aOffset], na);
            place(bBuf, &b[bOffset], nb);
            for (uint32_t i = 0; i < n; i++)
            {
                setBits(&dst[i], isNaN(bitsOf(&expected[pos + i])) ? 0x0000U : QNAN);
            }
            for (uint32_t i = n; i < n + GUARD; i++)
            {
                setBits(&dst[i], CANARY);
            }
            ma.numRows = (uint16_t)rows;
            ma.numCols = (uint16_t)inner;
            ma.pData = aBuf;
            mb.numRows = (uint16_t)inner;
            mb.numCols = (uint16_t)cols;
            mb.pData = bBuf;
            md.numRows = (uint16_t)rows;
            md.numCols = (uint16_t)cols;
            md.pData = dst;

            status = arm_mat_cmplx_mult_f16(&ma, &mb, &md);

            ASSERT_TRUE(status == ARM_MATH_SUCCESS);
            for (uint32_t i = n; i < n + GUARD; i++)
            {
                ASSERT_TRUE(bitsOf(&dst[i]) == CANARY);
            }
            for (uint32_t i = 0; i < n; i++)
            {
                ASSERT_TRUE(laneRight(bitsOf(&dst[i]), bitsOf(&expected[pos + i])));
            }
            memcpy(&out[pos], dst, n * sizeof(float16_t));
            pos += n;
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
    }

    void BinaryExactF16::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)params;
        inputsA.reload(BinaryExactF16::INPUTSA_F16_ID,mgr);
        inputsB.reload(BinaryExactF16::INPUTSB_F16_ID,mgr);
        configs.reload(BinaryExactF16::CONFIGS_U32_ID,mgr);
        ref.reload(BinaryExactF16::REFS_F16_ID,mgr);
        output.create(ref.nbSamples(),BinaryExactF16::OUT_F16_ID,mgr);
    }

    void BinaryExactF16::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
