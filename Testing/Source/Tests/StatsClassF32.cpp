#include "StatsClassF32.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "Error.h"

/*
 * Ambiq: arm_kullback_leibler_f32 at the inputs Arm's StatsTestsF32 patterns leave out (AMBIQ_PATCHES.md
 * #TBD): zeros, subnormals, the largest values, negatives, infinities and NaN in either vector.
 * PatternGeneration/StatsClass.py takes the values and the references from the model of
 * Regression/run_mve_kullback_leibler_special.py: the plain C expression, pA * logf(pB / pA) summed and
 * negated, in IEEE arithmetic.
 *
 * A NaN reference needs a NaN, an infinite one the same infinity, and a finite one a finite result within
 * REL_ERROR of StatsTestsF32, with an absolute term for a reference at zero.
 *
 * Each configuration row is a call: its blockSize, the row of ordinary values it starts from, and the position
 * and the number of the special pair it puts there. The GUARD elements after each input are NaN, so a path
 * that reads them does not return a finite result.
 */

#define MAX_N 33U
#define GUARD 8U
#define NAN_BITS 0x7FC00000U
/* StatsTestsF32.cpp: REL_ERROR. The absolute term is the rounding of 33 float32 terms below 1. */
#define ABS_ERROR (4.0e-6)
#define REL_ERROR (1.0e-5)

static float32_t a[MAX_N + GUARD], b[MAX_N + GUARD];

static uint32_t bitsOf(const float32_t *p)
{
    uint32_t bits;

    memcpy(&bits, p, sizeof(bits));
    return bits;
}

static void setBits(float32_t *p, uint32_t bits)
{
    memcpy(p, &bits, sizeof(bits));
}

/* An all-ones exponent, read from the bits: -ffast-math may fold isnan() and isinf(). */
static bool nonFinite(uint32_t bits)
{
    return (bits & 0x7F800000U) == 0x7F800000U;
}

static bool isNaN(uint32_t bits)
{
    return nonFinite(bits) && (bits & 0x007FFFFFU) != 0U;
}

static bool right(const float32_t *got, const float32_t *expected)
{
    const uint32_t g = bitsOf(got), e = bitsOf(expected);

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

    void StatsClassF32::test_kullback_leibler_class_f32()
    {
        const float32_t *rowsA = baseA.ptr();
        const float32_t *rowsB = baseB.ptr();
        const float32_t *special = pairs.ptr();
        const uint32_t *cfg = configs.ptr();
        const float32_t *expected = ref.ptr();
        float32_t *out = output.ptr();
        const unsigned long nbRows = configs.nbSamples() / 4;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 4 == 0 && nbRows == ref.nbSamples());
        ASSERT_TRUE(baseA.nbSamples() % MAX_N == 0 && baseA.nbSamples() == baseB.nbSamples());
        for (unsigned long r = 0; r < nbRows; r++, cfg += 4)
        {
            const uint32_t n = cfg[0], base = cfg[1], position = cfg[2], pair = cfg[3];
            float32_t result;

            ASSERT_TRUE(n <= MAX_N && position < n && base < baseA.nbSamples() / MAX_N);
            ASSERT_TRUE(pair < pairs.nbSamples() / 2);
            memcpy(a, &rowsA[base * MAX_N], n * sizeof(float32_t));
            memcpy(b, &rowsB[base * MAX_N], n * sizeof(float32_t));
            for (uint32_t i = n; i < n + GUARD; i++)
            {
                setBits(&a[i], NAN_BITS);
                setBits(&b[i], NAN_BITS);
            }
            a[position] = special[2 * pair];
            b[position] = special[2 * pair + 1];

            result = arm_kullback_leibler_f32(a, b, n);

            ASSERT_TRUE(right(&result, &expected[r]));
            out[r] = result;
        }
        ASSERT_EMPTY_TAIL(output);
    }

    void StatsClassF32::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)params;
        switch(id)
        {
            case StatsClassF32::TEST_KULLBACK_LEIBLER_CLASS_F32_1:
               baseA.reload(StatsClassF32::BASEA_F32_ID,mgr);
               baseB.reload(StatsClassF32::BASEB_F32_ID,mgr);
               pairs.reload(StatsClassF32::PAIRS_F32_ID,mgr);
               configs.reload(StatsClassF32::CONFIGS_U32_ID,mgr);
               ref.reload(StatsClassF32::REFS_F32_ID,mgr);
            break;
        }
        output.create(ref.nbSamples(),StatsClassF32::OUT_F32_ID,mgr);
    }

    void StatsClassF32::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
