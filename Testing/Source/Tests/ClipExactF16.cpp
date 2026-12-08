#include "ClipExactF16.h"
#include "ClipExactCommon.h"

/*
 * Ambiq: arm_clip_f16 against its scalar path, bit for bit; the float16 companion of ClipExact.
 */

    void ClipExactF16::test_clip_f16()
    {
        runClipCalls(configs, inputs, bounds, output, ref,
                     [](const float16_t *src, float16_t *dst, float16_t low, float16_t high, uint32_t n)
                     { arm_clip_f16(src, dst, low, high, n); });
    }

    void ClipExactF16::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)id;
       (void)params;
       configs.reload(ClipExactF16::CONFIGS_U32_ID,mgr);
       inputs.reload(ClipExactF16::INPUTS_F16_ID,mgr);
       bounds.reload(ClipExactF16::BOUNDS_F16_ID,mgr);
       ref.reload(ClipExactF16::REF_F16_ID,mgr);
       output.create(ref.nbSamples(),ClipExactF16::OUT_ID,mgr);
    }

    void ClipExactF16::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
