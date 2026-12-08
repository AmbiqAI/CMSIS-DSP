#include "FilterZeroLength.h"
#include <stdio.h>
#include "Error.h"
#include "FilterZeroLengthCheck.h"

using namespace FilterZeroLengthCheck;

template <typename T>
static bool cleared(const T *state, size_t count)
{
    for (size_t i = 0; i < count; ++i)
    {
        if (state[i] != (T)0)
        {
            return false;
        }
    }
    return true;
}

#define COEFFS(T) reinterpret_cast<T *>(b.coeffs)
#define STATE(T) reinterpret_cast<T *>(b.state)
#define SRC(T) reinterpret_cast<T *>(b.src)
#define DST(T) reinterpret_cast<T *>(b.dst)

    void FilterZeroLength::test_biquad_df1_zero_stages()
    {
        Buffers b;
        for (uint32_t blockSize : BLOCKS)
        {
            arm_biquad_casd_df1_inst_f32 f32;
            arm_biquad_casd_df1_inst_q31 q31;
            arm_biquad_casd_df1_inst_q15 q15;
            arm_biquad_cas_df1_32x64_ins_q31 q31x64;

            arm_biquad_cascade_df1_init_f32(&f32, 0U, COEFFS(float32_t), STATE(float32_t));
            fill(b);
            arm_biquad_cascade_df1_f32(&f32, SRC(float32_t), DST(float32_t), blockSize);
            ASSERT_TRUE(untouched(b));

            arm_biquad_cascade_df1_init_q31(&q31, 0U, COEFFS(q31_t), STATE(q31_t), 1);
            fill(b);
            arm_biquad_cascade_df1_q31(&q31, SRC(q31_t), DST(q31_t), blockSize);
            ASSERT_TRUE(untouched(b));
            arm_biquad_cascade_df1_fast_q31(&q31, SRC(q31_t), DST(q31_t), blockSize);
            ASSERT_TRUE(untouched(b));

            arm_biquad_cascade_df1_init_q15(&q15, 0U, COEFFS(q15_t), STATE(q15_t), 1);
            fill(b);
            arm_biquad_cascade_df1_q15(&q15, SRC(q15_t), DST(q15_t), blockSize);
            ASSERT_TRUE(untouched(b));
            arm_biquad_cascade_df1_fast_q15(&q15, SRC(q15_t), DST(q15_t), blockSize);
            ASSERT_TRUE(untouched(b));

            arm_biquad_cas_df1_32x64_init_q31(&q31x64, 0U, COEFFS(q31_t), STATE(q63_t), 1);
            fill(b);
            arm_biquad_cas_df1_32x64_q31(&q31x64, SRC(q31_t), DST(q31_t), blockSize);
            ASSERT_TRUE(untouched(b));
        }
    }

    void FilterZeroLength::test_biquad_df2T_zero_stages()
    {
        Buffers b;
        for (uint32_t blockSize : BLOCKS)
        {
            arm_biquad_cascade_df2T_instance_f32 f32;
            arm_biquad_cascade_df2T_instance_f64 f64;
            arm_biquad_cascade_stereo_df2T_instance_f32 stereo;

            arm_biquad_cascade_df2T_init_f32(&f32, 0U, COEFFS(float32_t), STATE(float32_t));
            fill(b);
            arm_biquad_cascade_df2T_f32(&f32, SRC(float32_t), DST(float32_t), blockSize);
            ASSERT_TRUE(untouched(b));

            arm_biquad_cascade_df2T_init_f64(&f64, 0U, COEFFS(float64_t), STATE(float64_t));
            fill(b);
            arm_biquad_cascade_df2T_f64(&f64, SRC(float64_t), DST(float64_t), blockSize);
            ASSERT_TRUE(untouched(b));

            arm_biquad_cascade_stereo_df2T_init_f32(&stereo, 0U, COEFFS(float32_t), STATE(float32_t));
            fill(b);
            arm_biquad_cascade_stereo_df2T_f32(&stereo, SRC(float32_t), DST(float32_t), blockSize);
            ASSERT_TRUE(untouched(b));
        }
    }

    void FilterZeroLength::test_fir_zero_taps()
    {
        Buffers b;
        for (uint32_t blockSize : BLOCKS)
        {
            arm_fir_instance_f64 f64;
            arm_fir_instance_f32 f32;
            arm_fir_instance_q31 q31;
            arm_fir_instance_q7 q7;

            arm_fir_init_f64(&f64, 0U, COEFFS(float64_t), STATE(float64_t), blockSize);
            fill(b);
            arm_fir_f64(&f64, SRC(float64_t), DST(float64_t), blockSize);
            ASSERT_TRUE(untouched(b));

            arm_fir_init_f32(&f32, 0U, COEFFS(float32_t), STATE(float32_t), blockSize);
            fill(b);
            arm_fir_f32(&f32, SRC(float32_t), DST(float32_t), blockSize);
            ASSERT_TRUE(untouched(b));

            arm_fir_init_q31(&q31, 0U, COEFFS(q31_t), STATE(q31_t), blockSize);
            fill(b);
            arm_fir_q31(&q31, SRC(q31_t), DST(q31_t), blockSize);
            ASSERT_TRUE(untouched(b));
            arm_fir_fast_q31(&q31, SRC(q31_t), DST(q31_t), blockSize);
            ASSERT_TRUE(untouched(b));

            arm_fir_init_q7(&q7, 0U, COEFFS(q7_t), STATE(q7_t), blockSize);
            fill(b);
            arm_fir_q7(&q7, SRC(q7_t), DST(q7_t), blockSize);
            ASSERT_TRUE(untouched(b));
        }
    }

    /* With no tap and a block size of 0 the state length numTaps + blockSize - 1 is -1: nothing is cleared. */
    void FilterZeroLength::test_fir_init_empty()
    {
        Buffers b;
        arm_fir_instance_f64 f64;
        arm_fir_instance_f32 f32;
        arm_fir_instance_q31 q31;
        arm_fir_instance_q7 q7;

        fill(b);
        arm_fir_init_f64(&f64, 0U, COEFFS(float64_t), STATE(float64_t), 0U);
        arm_fir_init_f32(&f32, 0U, COEFFS(float32_t), STATE(float32_t), 0U);
        arm_fir_init_q31(&q31, 0U, COEFFS(q31_t), STATE(q31_t), 0U);
        arm_fir_init_q7(&q7, 0U, COEFFS(q7_t), STATE(q7_t), 0U);
        ASSERT_TRUE(untouched(b));
        ASSERT_TRUE(f64.numTaps == 0U && f64.pState == STATE(float64_t) && f64.pCoeffs == COEFFS(float64_t));
        ASSERT_TRUE(f32.numTaps == 0U && f32.pState == STATE(float32_t) && f32.pCoeffs == COEFFS(float32_t));
        ASSERT_TRUE(q31.numTaps == 0U && q31.pState == STATE(q31_t) && q31.pCoeffs == COEFFS(q31_t));
        ASSERT_TRUE(q7.numTaps == 0U && q7.pState == STATE(q7_t) && q7.pCoeffs == COEFFS(q7_t));

        /* 3 taps and a block of 4 clear at least numTaps + blockSize - 1 = 6 state values. */
        fill(b);
        arm_fir_init_f64(&f64, 3U, COEFFS(float64_t), STATE(float64_t), 4U);
        ASSERT_TRUE(cleared(STATE(float64_t), 6U));
        fill(b);
        arm_fir_init_f32(&f32, 3U, COEFFS(float32_t), STATE(float32_t), 4U);
        ASSERT_TRUE(cleared(STATE(float32_t), 6U));
        fill(b);
        arm_fir_init_q31(&q31, 3U, COEFFS(q31_t), STATE(q31_t), 4U);
        ASSERT_TRUE(cleared(STATE(q31_t), 6U));
        fill(b);
        arm_fir_init_q7(&q7, 3U, COEFFS(q7_t), STATE(q7_t), 4U);
        ASSERT_TRUE(cleared(STATE(q7_t), 6U));
    }

    /* An init that returns a status refuses 0 taps without touching the instance or the buffers. */
    void FilterZeroLength::test_fir_status_init_zero_taps()
    {
        Buffers b;
        for (uint32_t blockSize : BLOCKS)
        {
            arm_fir_instance_q15 fir;
            arm_fir_decimate_instance_f64 df64;
            arm_fir_decimate_instance_f32 df32;
            arm_fir_decimate_instance_q31 dq31;
            arm_fir_decimate_instance_q15 dq15;
            arm_fir_interpolate_instance_f32 if32;
            arm_fir_interpolate_instance_q31 iq31;
            arm_fir_interpolate_instance_q15 iq15;
            const uint32_t decimated = blockSize * 2U;

            memset(&fir, CANARY, sizeof(fir));
            memset(&df64, CANARY, sizeof(df64));
            memset(&df32, CANARY, sizeof(df32));
            memset(&dq31, CANARY, sizeof(dq31));
            memset(&dq15, CANARY, sizeof(dq15));
            memset(&if32, CANARY, sizeof(if32));
            memset(&iq31, CANARY, sizeof(iq31));
            memset(&iq15, CANARY, sizeof(iq15));
            fill(b);
            ASSERT_TRUE(arm_fir_init_q15(&fir, 0U, COEFFS(q15_t), STATE(q15_t), blockSize) == ARM_MATH_ARGUMENT_ERROR);
            ASSERT_TRUE(arm_fir_decimate_init_f64(&df64, 0U, 2U, COEFFS(float64_t), STATE(float64_t), decimated)
                        == ARM_MATH_ARGUMENT_ERROR);
            ASSERT_TRUE(arm_fir_decimate_init_f32(&df32, 0U, 2U, COEFFS(float32_t), STATE(float32_t), decimated)
                        == ARM_MATH_ARGUMENT_ERROR);
            ASSERT_TRUE(arm_fir_decimate_init_q31(&dq31, 0U, 2U, COEFFS(q31_t), STATE(q31_t), decimated)
                        == ARM_MATH_ARGUMENT_ERROR);
            ASSERT_TRUE(arm_fir_decimate_init_q15(&dq15, 0U, 2U, COEFFS(q15_t), STATE(q15_t), decimated)
                        == ARM_MATH_ARGUMENT_ERROR);
            ASSERT_TRUE(arm_fir_interpolate_init_f32(&if32, 2U, 0U, COEFFS(float32_t), STATE(float32_t), blockSize)
                        == ARM_MATH_ARGUMENT_ERROR);
            ASSERT_TRUE(arm_fir_interpolate_init_q31(&iq31, 2U, 0U, COEFFS(q31_t), STATE(q31_t), blockSize)
                        == ARM_MATH_ARGUMENT_ERROR);
            ASSERT_TRUE(arm_fir_interpolate_init_q15(&iq15, 2U, 0U, COEFFS(q15_t), STATE(q15_t), blockSize)
                        == ARM_MATH_ARGUMENT_ERROR);
            ASSERT_TRUE(untouched(b));
            const unsigned char *instances[] = {
                reinterpret_cast<const unsigned char *>(&fir), reinterpret_cast<const unsigned char *>(&df64),
                reinterpret_cast<const unsigned char *>(&df32), reinterpret_cast<const unsigned char *>(&dq31),
                reinterpret_cast<const unsigned char *>(&dq15), reinterpret_cast<const unsigned char *>(&if32),
                reinterpret_cast<const unsigned char *>(&iq31), reinterpret_cast<const unsigned char *>(&iq15)};
            const size_t sizes[] = {sizeof(fir), sizeof(df64), sizeof(df32), sizeof(dq31),
                                    sizeof(dq15), sizeof(if32), sizeof(iq31), sizeof(iq15)};
            for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
            {
                for (size_t j = 0; j < sizes[i]; ++j)
                {
                    ASSERT_TRUE(instances[i][j] == CANARY);
                }
            }

            /* 4 taps are accepted by each of them. */
            ASSERT_TRUE(arm_fir_init_q15(&fir, 4U, COEFFS(q15_t), STATE(q15_t), blockSize) == ARM_MATH_SUCCESS);
            ASSERT_TRUE(arm_fir_decimate_init_f64(&df64, 4U, 2U, COEFFS(float64_t), STATE(float64_t), decimated)
                        == ARM_MATH_SUCCESS);
            ASSERT_TRUE(arm_fir_decimate_init_f32(&df32, 4U, 2U, COEFFS(float32_t), STATE(float32_t), decimated)
                        == ARM_MATH_SUCCESS);
            ASSERT_TRUE(arm_fir_decimate_init_q31(&dq31, 4U, 2U, COEFFS(q31_t), STATE(q31_t), decimated)
                        == ARM_MATH_SUCCESS);
            ASSERT_TRUE(arm_fir_decimate_init_q15(&dq15, 4U, 2U, COEFFS(q15_t), STATE(q15_t), decimated)
                        == ARM_MATH_SUCCESS);
            ASSERT_TRUE(arm_fir_interpolate_init_f32(&if32, 2U, 4U, COEFFS(float32_t), STATE(float32_t), blockSize)
                        == ARM_MATH_SUCCESS);
            ASSERT_TRUE(arm_fir_interpolate_init_q31(&iq31, 2U, 4U, COEFFS(q31_t), STATE(q31_t), blockSize)
                        == ARM_MATH_SUCCESS);
            ASSERT_TRUE(arm_fir_interpolate_init_q15(&iq15, 2U, 4U, COEFFS(q15_t), STATE(q15_t), blockSize)
                        == ARM_MATH_SUCCESS);
        }
    }

    void FilterZeroLength::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)params;
        (void)mgr;
    }

    void FilterZeroLength::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)mgr;
    }
