#include "DistanceClassF16.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "Error.h"

/*
 * Ambiq: arm_jensenshannon_distance_f16 at the inputs Arm's DistanceTestsF16 patterns leave out (AMBIQ_PATCHES.md,
 * Jensen-Shannon special inputs): subnormals, the largest values and means from 2^14 up in either vector, which
 * the Helium loop hands to the plain C computation. PatternGeneration/DistanceClass.py takes the values from
 * Regression/run_mve_jensenshannon_special.py and the references from its model of the plain C path.
 *
 * A finite reference needs a finite result within REL_JS_ERROR of DistanceTestsF16, with an absolute term.
 *
 * Each configuration row is a call: its blockSize, the row of ordinary values it starts from, and the position
 * and the number of the special pair it puts there. The GUARD elements after each input are NaN, so a path
 * that reads them does not return a finite result.
 */

#define MAX_N 33U
#define GUARD 8U
#define NAN_BITS 0x7E00U
/* DistanceTestsF16.cpp: REL_JS_ERROR, with an absolute term for a small reference. */
#define ABS_ERROR (1.0e-2)
#define REL_ERROR (3.0e-2)

static float16_t a[MAX_N + GUARD], b[MAX_N + GUARD];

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

/* An all-ones exponent, read from the bits: -ffast-math may fold isnan() and isinf(). */
static bool nonFinite(uint16_t bits)
{
    return (bits & 0x7C00U) == 0x7C00U;
}

static bool isNaN(uint16_t bits)
{
    return nonFinite(bits) && (bits & 0x03FFU) != 0U;
}

static bool right(const float16_t *got, const float16_t *expected)
{
    const uint16_t g = bitsOf(got), e = bitsOf(expected);

    if (isNaN(e))
    {
        return isNaN(g);
    }
    if (nonFinite(e))
    {
        return g == e;
    }
    if (nonFinite(g))
    {
        return false;
    }
    return fabs((double)(float)*got - (double)(float)*expected) <= ABS_ERROR + REL_ERROR * fabs((double)(float)*expected);
}

    void DistanceClassF16::test_jensenshannon_class_f16()
    {
        const float16_t *rowsA = baseA.ptr();
        const float16_t *rowsB = baseB.ptr();
        const float16_t *special = pairs.ptr();
        const uint32_t *cfg = configs.ptr();
        const float16_t *expected = ref.ptr();
        float16_t *out = output.ptr();
        const unsigned long nbRows = configs.nbSamples() / 4;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 4 == 0 && nbRows == ref.nbSamples());
        ASSERT_TRUE(baseA.nbSamples() % MAX_N == 0 && baseA.nbSamples() == baseB.nbSamples());
        for (unsigned long r = 0; r < nbRows; r++, cfg += 4)
        {
            const uint32_t n = cfg[0], base = cfg[1], position = cfg[2], pair = cfg[3];
            float16_t result;

            ASSERT_TRUE(n <= MAX_N && position < n && base < baseA.nbSamples() / MAX_N);
            ASSERT_TRUE(pair < pairs.nbSamples() / 2);
            memcpy(a, &rowsA[base * MAX_N], n * sizeof(float16_t));
            memcpy(b, &rowsB[base * MAX_N], n * sizeof(float16_t));
            for (uint32_t i = n; i < n + GUARD; i++)
            {
                setBits(&a[i], NAN_BITS);
                setBits(&b[i], NAN_BITS);
            }
            a[position] = special[2 * pair];
            b[position] = special[2 * pair + 1];

            result = arm_jensenshannon_distance_f16(a, b, n);

            ASSERT_TRUE(right(&result, &expected[r]));
            out[r] = result;
        }
        ASSERT_EMPTY_TAIL(output);
    }

    void DistanceClassF16::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)params;
        switch(id)
        {
            case DistanceClassF16::TEST_JENSENSHANNON_CLASS_F16_1:
               baseA.reload(DistanceClassF16::BASEA_F16_ID,mgr);
               baseB.reload(DistanceClassF16::BASEB_F16_ID,mgr);
               pairs.reload(DistanceClassF16::PAIRS_F16_ID,mgr);
               configs.reload(DistanceClassF16::CONFIGS_U32_ID,mgr);
               ref.reload(DistanceClassF16::REFS_F16_ID,mgr);
            break;
        }
        output.create(ref.nbSamples(),DistanceClassF16::OUT_F16_ID,mgr);
    }

    void DistanceClassF16::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
