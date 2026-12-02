#include "ControllerSinCosF32.h"
#include "Error.h"
#include <math.h>

/*
 * ControllerSinCos.py covers a dense sweep, all 512 table nodes and their
 * neighbors, +/-180, signed zero, and documented out-of-range finite inputs.
 * Despite the older group documentation's linear/360 description, the kernel
 * uses cubic Hermite interpolation with h = 2*pi/512. Its exact-arithmetic
 * error is <= h^4/384 (|f''''| <= 1). For our |theta/360| <= 3.01, range
 * reduction contributes <= 2*pi*3.01*2u, u = 2^-24; allow another 20u for
 * table and polynomial rounding. The sum is < 4e-6, on every build variant.
 * References retain NumPy float64 precision; no relative tolerance at zeros.
 */
#define ABS_ERROR 4.0e-6
#define CANARY 4096.0f

void ControllerSinCosF32::test_sin_cos_f32()
{
    const float32_t *angles = inputs.ptr();
    const float64_t *expected = ref.ptr();
    float32_t *out = output.ptr();
    bool accurate = true;

    ASSERT_TRUE(inputs.nbSamples() > 0 && ref.nbSamples() == 2 * inputs.nbSamples());
    for (unsigned long i = 0; i < inputs.nbSamples(); i++)
    {
        float32_t sine[3] = {CANARY, CANARY, CANARY};
        float32_t cosine[3] = {CANARY, CANARY, CANARY};
        arm_sin_cos_f32(angles[i], &sine[1], &cosine[1]);
        ASSERT_TRUE(sine[0] == CANARY && sine[2] == CANARY);
        ASSERT_TRUE(cosine[0] == CANARY && cosine[2] == CANARY);
        out[2 * i] = sine[1];
        out[2 * i + 1] = cosine[1];
        for (unsigned long j = 2 * i; j < 2 * i + 2; j++)
        {
            accurate &= fabs((double)out[j] - expected[j]) <= ABS_ERROR;
        }
    }
    ASSERT_EMPTY_TAIL(output);
    ASSERT_TRUE(accurate);
}

void ControllerSinCosF32::setUp(Testing::testID_t id, std::vector<Testing::param_t>& params, Client::PatternMgr *mgr)
{
    (void)id;
    (void)params;
    inputs.reload(ControllerSinCosF32::INPUTS_F32_ID, mgr);
    ref.reload(ControllerSinCosF32::REFS_F64_ID, mgr);
    output.create(ref.nbSamples(), ControllerSinCosF32::OUT_F32_ID, mgr);
}

void ControllerSinCosF32::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
{
    (void)id;
    output.dump(mgr);
}
