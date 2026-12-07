#include "FastMathClassF16.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "Error.h"

/*
 * Ambiq: arm_vlog_f16 and arm_vexp_f16 at the inputs Arm's FastMathF16 patterns leave out (AMBIQ_PATCHES.md
 * #137): zeros, subnormals, negatives, infinities, NaN, the overflow threshold and the underflow range of the
 * exponential. PatternGeneration/FastMathClassF16.py takes the inputs and the references (logf and expf rounded
 * to float16) from the model of Regression/run_mve_fast_math_f16_exact.py.
 *
 * An infinite reference needs the same infinity, a NaN reference a NaN and a finite one a finite result. A
 * finite result is held to the bound of FastMathF16 where every path meets it: the logarithm of a subnormal and
 * the exponential of an input up to zero.
 *
 * arm_vinverse_f16 (AMBIQ_PATCHES.md #TBD) returns 1/x rounded to float16 on every path: the same bits as the
 * reference of Regression/run_mve_vinverse_f16.py, and a NaN for a NaN.
 *
 * Each configuration row is a call: its blockSize and the offset of its first input. The outputs are preset to
 * a value their reference rejects, so an element that is not written fails, and the GUARD elements after them
 * must stay untouched.
 */

#define GUARD 16U
#define MAX_N 64U
#define CANARY 0x5A5AU
/* FastMathF16.cpp */
#define REL_ERROR (1.0e-3)
#define ABS_ERROR (1.0e-3)

static float16_t dst[MAX_N + GUARD];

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

static bool laneRight(const float16_t *got, const float16_t *expected, bool bounded)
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
    if (!bounded)
    {
        return true;
    }
    return fabs((double)(float)*got - (double)(float)*expected) <= ABS_ERROR + REL_ERROR * fabs((double)(float)*expected);
}

/* Whether a finite result of this input is held to the bound on every path. */
static bool bounded(bool isExp, uint16_t in)
{
    if (isExp)
    {
        return (in & 0x8000U) != 0U || in == 0U;
    }
    return (uint16_t)(in - 0x0400U) >= 0x7800U;
}

/* Presets the outputs of a call and the guard after them. */
static void preset(const float16_t *expected, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
    {
        setBits(&dst[i], nonFinite(bitsOf(&expected[i])) ? 0x0000U : 0x7E00U);
    }
    for (uint32_t i = n; i < n + GUARD; i++)
    {
        setBits(&dst[i], CANARY);
    }
}

static void verify(bool isExp, const float16_t *x, const float16_t *expected, uint32_t n)
{
    for (uint32_t i = n; i < n + GUARD; i++)
    {
        ASSERT_TRUE(bitsOf(&dst[i]) == CANARY);
    }
    for (uint32_t i = 0; i < n; i++)
    {
        ASSERT_TRUE(laneRight(&dst[i], &expected[i], bounded(isExp, bitsOf(&x[i]))));
    }
}

    void FastMathClassF16::test_vlog_class_f16()
    {
        const float16_t *x = inputs.ptr();
        const uint32_t *cfg = configs.ptr();
        const float16_t *expected = ref.ptr();
        float16_t *out = output.ptr();
        const unsigned long nbRows = configs.nbSamples() / 2;
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 2 == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 2)
        {
            const uint32_t n = cfg[0], offset = cfg[1];

            ASSERT_TRUE(n <= MAX_N && offset <= inputs.nbSamples() && n <= inputs.nbSamples() - offset);
            ASSERT_TRUE(pos <= ref.nbSamples() && n <= ref.nbSamples() - pos);
            preset(&expected[pos], n);

            arm_vlog_f16(&x[offset], dst, n);

            verify(false, &x[offset], &expected[pos], n);
            memcpy(&out[pos], dst, n * sizeof(float16_t));
            pos += n;
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
    }

    void FastMathClassF16::test_vexp_class_f16()
    {
        const float16_t *x = inputs.ptr();
        const uint32_t *cfg = configs.ptr();
        const float16_t *expected = ref.ptr();
        float16_t *out = output.ptr();
        const unsigned long nbRows = configs.nbSamples() / 2;
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 2 == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 2)
        {
            const uint32_t n = cfg[0], offset = cfg[1];

            ASSERT_TRUE(n <= MAX_N && offset <= inputs.nbSamples() && n <= inputs.nbSamples() - offset);
            ASSERT_TRUE(pos <= ref.nbSamples() && n <= ref.nbSamples() - pos);
            preset(&expected[pos], n);

            arm_vexp_f16(&x[offset], dst, n);

            verify(true, &x[offset], &expected[pos], n);
            memcpy(&out[pos], dst, n * sizeof(float16_t));
            pos += n;
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
    }

    void FastMathClassF16::test_vinverse_class_f16()
    {
        const float16_t *x = inputs.ptr();
        const uint32_t *cfg = configs.ptr();
        const float16_t *expected = ref.ptr();
        float16_t *out = output.ptr();
        const unsigned long nbRows = configs.nbSamples() / 2;
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 2 == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 2)
        {
            const uint32_t n = cfg[0], offset = cfg[1];

            ASSERT_TRUE(n <= MAX_N && offset <= inputs.nbSamples() && n <= inputs.nbSamples() - offset);
            ASSERT_TRUE(pos <= ref.nbSamples() && n <= ref.nbSamples() - pos);
            preset(&expected[pos], n);

            arm_vinverse_f16(&x[offset], dst, n);

            for (uint32_t i = n; i < n + GUARD; i++)
            {
                ASSERT_TRUE(bitsOf(&dst[i]) == CANARY);
            }
            for (uint32_t i = 0; i < n; i++)
            {
                const uint16_t e = bitsOf(&expected[pos + i]);
                ASSERT_TRUE(isNaN(e) ? isNaN(bitsOf(&dst[i])) : bitsOf(&dst[i]) == e);
            }
            memcpy(&out[pos], dst, n * sizeof(float16_t));
            pos += n;
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
    }

    void FastMathClassF16::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)params;
        switch(id)
        {
            case FastMathClassF16::TEST_VLOG_CLASS_F16_1:
               inputs.reload(FastMathClassF16::LOGINPUTS_F16_ID,mgr);
               configs.reload(FastMathClassF16::LOGCONFIGS_U32_ID,mgr);
               ref.reload(FastMathClassF16::LOGREFS_F16_ID,mgr);
            break;

            case FastMathClassF16::TEST_VEXP_CLASS_F16_2:
               inputs.reload(FastMathClassF16::EXPINPUTS_F16_ID,mgr);
               configs.reload(FastMathClassF16::EXPCONFIGS_U32_ID,mgr);
               ref.reload(FastMathClassF16::EXPREFS_F16_ID,mgr);
            break;

            case FastMathClassF16::TEST_VINVERSE_CLASS_F16_3:
               inputs.reload(FastMathClassF16::INVINPUTS_F16_ID,mgr);
               configs.reload(FastMathClassF16::INVCONFIGS_U32_ID,mgr);
               ref.reload(FastMathClassF16::INVREFS_F16_ID,mgr);
            break;
        }
        output.create(ref.nbSamples(),FastMathClassF16::OUT_F16_ID,mgr);
    }

    void FastMathClassF16::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
