#include "ClipExact.h"
#include "ClipExactCommon.h"

/*
 * Ambiq: arm_clip_q7, arm_clip_q15, arm_clip_q31 and arm_clip_f32 against their scalar path, bit for bit, at block
 * sizes 0 to 64, 100, 255 and 257, so that every branch of the Helium kernels runs for every vector length.
 * PatternGeneration/ClipExact.py computes the references; every variant, Helium or not, must match them exactly.
 */

    void ClipExact::test_clip_q7()
    {
        runClipCalls(configs, inputsQ7, boundsQ7, outputQ7, refQ7,
                     [](const q7_t *src, q7_t *dst, q7_t low, q7_t high, uint32_t n)
                     { arm_clip_q7(src, dst, low, high, n); });
    }

    void ClipExact::test_clip_q15()
    {
        runClipCalls(configs, inputsQ15, boundsQ15, outputQ15, refQ15,
                     [](const q15_t *src, q15_t *dst, q15_t low, q15_t high, uint32_t n)
                     { arm_clip_q15(src, dst, low, high, n); });
    }

    void ClipExact::test_clip_q31()
    {
        runClipCalls(configs, inputsQ31, boundsQ31, outputQ31, refQ31,
                     [](const q31_t *src, q31_t *dst, q31_t low, q31_t high, uint32_t n)
                     { arm_clip_q31(src, dst, low, high, n); });
    }

    void ClipExact::test_clip_f32()
    {
        runClipCalls(configs, inputsF32, boundsF32, outputF32, refF32,
                     [](const float32_t *src, float32_t *dst, float32_t low, float32_t high, uint32_t n)
                     { arm_clip_f32(src, dst, low, high, n); });
    }

    void ClipExact::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)params;
       configs.reload(ClipExact::CONFIGS_U32_ID,mgr);
       switch(id)
       {
        case ClipExact::TEST_CLIP_Q7_1:
          inputsQ7.reload(ClipExact::INPUTS_Q7_ID,mgr);
          boundsQ7.reload(ClipExact::BOUNDS_Q7_ID,mgr);
          refQ7.reload(ClipExact::REF_Q7_ID,mgr);
          outputQ7.create(refQ7.nbSamples(),ClipExact::OUT_ID,mgr);
        break;

        case ClipExact::TEST_CLIP_Q15_2:
          inputsQ15.reload(ClipExact::INPUTS_Q15_ID,mgr);
          boundsQ15.reload(ClipExact::BOUNDS_Q15_ID,mgr);
          refQ15.reload(ClipExact::REF_Q15_ID,mgr);
          outputQ15.create(refQ15.nbSamples(),ClipExact::OUT_ID,mgr);
        break;

        case ClipExact::TEST_CLIP_Q31_3:
          inputsQ31.reload(ClipExact::INPUTS_Q31_ID,mgr);
          boundsQ31.reload(ClipExact::BOUNDS_Q31_ID,mgr);
          refQ31.reload(ClipExact::REF_Q31_ID,mgr);
          outputQ31.create(refQ31.nbSamples(),ClipExact::OUT_ID,mgr);
        break;

        case ClipExact::TEST_CLIP_F32_4:
          inputsF32.reload(ClipExact::INPUTS_F32_ID,mgr);
          boundsF32.reload(ClipExact::BOUNDS_F32_ID,mgr);
          refF32.reload(ClipExact::REF_F32_ID,mgr);
          outputF32.create(refF32.nbSamples(),ClipExact::OUT_ID,mgr);
        break;
       }
    }

    void ClipExact::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        switch(id)
        {
         case ClipExact::TEST_CLIP_Q7_1:
           outputQ7.dump(mgr);
         break;

         case ClipExact::TEST_CLIP_Q15_2:
           outputQ15.dump(mgr);
         break;

         case ClipExact::TEST_CLIP_Q31_3:
           outputQ31.dump(mgr);
         break;

         case ClipExact::TEST_CLIP_F32_4:
           outputF32.dump(mgr);
         break;
        }
    }
