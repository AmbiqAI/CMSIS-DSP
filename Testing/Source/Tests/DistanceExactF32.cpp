#include "DistanceExactF32.h"
#include <stdio.h>
#include "Error.h"

/*
 * Ambiq: arm_chebyshev_distance_f32 and _f64 at blockSize 0 to 5, 7 to 9 and 15 to 17, exactly. blockSize 0 gives
 * 0 without reading an element; the plain C paths read pA[0] and pB[0] and ran on for 2^32 - 1 elements, and the
 * float64 kernel returned -DBL_MAX. The inputs of PatternGeneration/DistanceExact.py are multiples of 1/256, so
 * the references are exact on every path. Regression/run_chebyshev_empty.py runs the same sizes against MPU guards.
 */

    void DistanceExactF32::test_chebyshev_distance_f32()
    {
        const uint32_t *n = sizes.ptr();
        const float32_t *a = inputA.ptr();
        const float32_t *b = inputB.ptr();
        float32_t *out = output.ptr();
        unsigned long used = 0;

        for (unsigned long i = 0; i < sizes.nbSamples(); i++)
        {
            ASSERT_TRUE(n[i] <= inputA.nbSamples() - used && inputA.nbSamples() == inputB.nbSamples());
            out[i] = arm_chebyshev_distance_f32(a + used, b + used, n[i]);
            used += n[i];
        }
        ASSERT_TRUE(used == inputA.nbSamples());
        ASSERT_EQ(output, ref);
    }

    void DistanceExactF32::test_chebyshev_distance_f64()
    {
        const uint32_t *n = sizes.ptr();
        const float64_t *a = inputA64.ptr();
        const float64_t *b = inputB64.ptr();
        float64_t *out = output64.ptr();
        unsigned long used = 0;

        for (unsigned long i = 0; i < sizes.nbSamples(); i++)
        {
            ASSERT_TRUE(n[i] <= inputA64.nbSamples() - used && inputA64.nbSamples() == inputB64.nbSamples());
            out[i] = arm_chebyshev_distance_f64(a + used, b + used, n[i]);
            used += n[i];
        }
        ASSERT_TRUE(used == inputA64.nbSamples());
        ASSERT_EQ(output64, ref64);
    }

    void DistanceExactF32::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)params;
       sizes.reload(DistanceExactF32::SIZES_U32_ID,mgr);
       switch(id)
       {
        case DistanceExactF32::TEST_CHEBYSHEV_DISTANCE_F64_2:
          inputA64.reload(DistanceExactF32::INPUTA_F64_ID,mgr);
          inputB64.reload(DistanceExactF32::INPUTB_F64_ID,mgr);
          ref64.reload(DistanceExactF32::REF_F64_ID,mgr);
          output64.create(ref64.nbSamples(),DistanceExactF32::OUT_F64_ID,mgr);
        break;

        default:
          inputA.reload(DistanceExactF32::INPUTA_F32_ID,mgr);
          inputB.reload(DistanceExactF32::INPUTB_F32_ID,mgr);
          ref.reload(DistanceExactF32::REF_F32_ID,mgr);
          output.create(ref.nbSamples(),DistanceExactF32::OUT_F32_ID,mgr);
        break;
       }
    }

    void DistanceExactF32::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        if (id == DistanceExactF32::TEST_CHEBYSHEV_DISTANCE_F64_2)
        {
            output64.dump(mgr);
        }
        else
        {
            output.dump(mgr);
        }
    }
