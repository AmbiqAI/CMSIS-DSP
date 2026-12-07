#include "DistanceExactF16.h"
#include <stdio.h>
#include "Error.h"

/*
 * Ambiq: arm_chebyshev_distance_f16 at blockSize 0 to 5, 7 to 9 and 15 to 17, exactly. blockSize 0 gives 0 without
 * reading an element; the plain C path read pA[0] and pB[0] and ran on for 2^32 - 1 elements. The inputs of
 * PatternGeneration/DistanceExact.py are multiples of 1/256 in [-4, 4], so the references are exact in float16 on
 * every path. Regression/run_chebyshev_empty.py runs the same sizes against MPU guards.
 */

    void DistanceExactF16::test_chebyshev_distance_f16()
    {
        const uint32_t *n = sizes.ptr();
        const float16_t *a = inputA.ptr();
        const float16_t *b = inputB.ptr();
        float16_t *out = output.ptr();
        unsigned long used = 0;

        for (unsigned long i = 0; i < sizes.nbSamples(); i++)
        {
            ASSERT_TRUE(n[i] <= inputA.nbSamples() - used && inputA.nbSamples() == inputB.nbSamples());
            out[i] = arm_chebyshev_distance_f16(a + used, b + used, n[i]);
            used += n[i];
        }
        ASSERT_TRUE(used == inputA.nbSamples());
        ASSERT_EQ(output, ref);
    }

    void DistanceExactF16::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)id;
       (void)params;
       sizes.reload(DistanceExactF16::SIZES_U32_ID,mgr);
       inputA.reload(DistanceExactF16::INPUTA_F16_ID,mgr);
       inputB.reload(DistanceExactF16::INPUTB_F16_ID,mgr);
       ref.reload(DistanceExactF16::REF_F16_ID,mgr);
       output.create(ref.nbSamples(),DistanceExactF16::OUT_F16_ID,mgr);
    }

    void DistanceExactF16::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
