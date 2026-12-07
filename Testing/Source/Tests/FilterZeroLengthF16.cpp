#include "FilterZeroLengthF16.h"
#include <stdio.h>
#include "Error.h"
#include "FilterZeroLengthCheck.h"

using namespace FilterZeroLengthCheck;

#define COEFFS reinterpret_cast<float16_t *>(b.coeffs)
#define STATE reinterpret_cast<float16_t *>(b.state)
#define SRC reinterpret_cast<float16_t *>(b.src)
#define DST reinterpret_cast<float16_t *>(b.dst)

    void FilterZeroLengthF16::test_biquad_zero_stages_f16()
    {
        Buffers b;
        for (uint32_t blockSize : BLOCKS)
        {
            arm_biquad_casd_df1_inst_f16 df1;
            arm_biquad_cascade_df2T_instance_f16 df2T;
            arm_biquad_cascade_stereo_df2T_instance_f16 stereo;

            arm_biquad_cascade_df1_init_f16(&df1, 0U, COEFFS, STATE);
            fill(b);
            arm_biquad_cascade_df1_f16(&df1, SRC, DST, blockSize);
            ASSERT_TRUE(untouched(b));

            arm_biquad_cascade_df2T_init_f16(&df2T, 0U, COEFFS, STATE);
            fill(b);
            arm_biquad_cascade_df2T_f16(&df2T, SRC, DST, blockSize);
            ASSERT_TRUE(untouched(b));

            arm_biquad_cascade_stereo_df2T_init_f16(&stereo, 0U, COEFFS, STATE);
            fill(b);
            arm_biquad_cascade_stereo_df2T_f16(&stereo, SRC, DST, blockSize);
            ASSERT_TRUE(untouched(b));
        }
    }

    void FilterZeroLengthF16::test_fir_zero_taps_f16()
    {
        Buffers b;
        arm_fir_instance_f16 fir;
        for (uint32_t blockSize : BLOCKS)
        {
            arm_fir_init_f16(&fir, 0U, COEFFS, STATE, blockSize);
            fill(b);
            arm_fir_f16(&fir, SRC, DST, blockSize);
            ASSERT_TRUE(untouched(b));
        }

        fill(b);
        arm_fir_init_f16(&fir, 0U, COEFFS, STATE, 0U);
        ASSERT_TRUE(untouched(b));
        ASSERT_TRUE(fir.numTaps == 0U && fir.pState == STATE && fir.pCoeffs == COEFFS);

        fill(b);
        arm_fir_init_f16(&fir, 3U, COEFFS, STATE, 4U);
        for (uint32_t i = 0; i < 6U; ++i)
        {
            ASSERT_TRUE((float32_t)STATE[i] == 0.0f);
        }
    }

    void FilterZeroLengthF16::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)params;
        (void)mgr;
    }

    void FilterZeroLengthF16::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)mgr;
    }
