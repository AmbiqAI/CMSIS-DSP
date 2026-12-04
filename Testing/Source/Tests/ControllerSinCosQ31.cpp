#include "ControllerSinCosQ31.h"
#include "Error.h"
#include <math.h>
#include <stdio.h>

/*
 * A full signed q31 turn maps theta to theta*pi/2^31 radians. The patterns
 * cover all table nodes, neighbors one angle LSB away, eight samples per
 * interval, random inputs, zero and both signed endpoints/saturation edges.
 * Cubic Hermite error <= (2*pi/512)^4/384. Allow 16 output LSBs for table
 * and Dn quantization, three truncated Horner products, final shift and
 * saturation: their sum is < 1e-8. This bound is unchanged on every variant.
 * Separately, every bit must match the Python model of the plain C arithmetic.
 * Do not excuse q31 derivative overflow by relaxing the NumPy accuracy bound.
 */
#define ABS_ERROR 1.0e-8
#define CANARY 0x12345678

void ControllerSinCosQ31::test_sin_cos_q31()
{
    const q31_t *angles = inputs.ptr();
    const float64_t *expected = ref.ptr();
    q31_t *out = output.ptr();
    bool accurate = true;
    double maxError = 0.0;
    unsigned long worst = 0;

    ASSERT_TRUE(inputs.nbSamples() > 0 && ref.nbSamples() == 2 * inputs.nbSamples());
    ASSERT_TRUE(exact.nbSamples() == ref.nbSamples());
    for (unsigned long i = 0; i < inputs.nbSamples(); i++)
    {
        q31_t sine[3] = {CANARY, CANARY, CANARY};
        q31_t cosine[3] = {CANARY, CANARY, CANARY};
        arm_sin_cos_q31(angles[i], &sine[1], &cosine[1]);
        ASSERT_TRUE(sine[0] == CANARY && sine[2] == CANARY);
        ASSERT_TRUE(cosine[0] == CANARY && cosine[2] == CANARY);
        out[2 * i] = sine[1];
        out[2 * i + 1] = cosine[1];
        for (unsigned long j = 2 * i; j < 2 * i + 2; j++)
        {
            const double error = fabs((double)out[j] / 2147483648.0 - expected[j]);
            accurate &= error <= ABS_ERROR;
            if (error > maxError)
            {
                maxError = error;
                worst = j;
            }
        }
    }
    ASSERT_EMPTY_TAIL(output);
    ASSERT_EQ(output, exact);
    if (!accurate)
    {
        printf("q31 theta=0x%08lx %s got=%.17g ref=%.17g error=%.17g\n",
               (unsigned long)(uint32_t)angles[worst / 2], worst % 2 ? "cos" : "sin",
               (double)out[worst] / 2147483648.0, expected[worst], maxError);
    }
    ASSERT_TRUE(accurate);
}

void ControllerSinCosQ31::setUp(Testing::testID_t id, std::vector<Testing::param_t>& params, Client::PatternMgr *mgr)
{
    (void)id;
    (void)params;
    inputs.reload(ControllerSinCosQ31::INPUTS_Q31_ID, mgr);
    ref.reload(ControllerSinCosQ31::REFS_F64_ID, mgr);
    exact.reload(ControllerSinCosQ31::EXACT_Q31_ID, mgr);
    output.create(ref.nbSamples(), ControllerSinCosQ31::OUT_Q31_ID, mgr);
}

void ControllerSinCosQ31::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
{
    (void)id;
    output.dump(mgr);
}
