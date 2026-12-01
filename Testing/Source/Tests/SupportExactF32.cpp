#include "SupportExactF32.h"
#include <stdio.h>
#include <string.h>
#include "Error.h"

/*
 * Ambiq: arm_float_to_q7, arm_float_to_q15 and arm_float_to_q31 against their scalar paths, bit for bit
 * (AMBIQ_PATCHES.md #131). PatternGeneration/SupportExactF32.py computes the references with the model of
 * Regression/run_mve_float_to_q_exact.py, so every variant, Helium or not, must match them exactly.
 *
 * The scalar paths truncate, or add +-0.5 first when the library is built with ARM_MATH_ROUNDING, which the
 * tests cannot see: the definition is private to the library. There are references for both builds, and
 * libraryRounding() asks the library which it is through arm_f64_to_q15, a plain C kernel that follows the same
 * macro. A library that answers neither way fails every test.
 *
 * Each configuration row is a call: its blockSize and the offset of its first input. The outputs are preset to
 * the complement of their references, so an element that is not written fails, and the GUARD elements after
 * them must stay untouched.
 */

#define GUARD 16U
#define MAX_N 64U
#define ROUNDING_UNKNOWN (-1)

static q7_t dstQ7[MAX_N + GUARD];
static q15_t dstQ15[MAX_N + GUARD];
static q31_t dstQ31[MAX_N + GUARD];

/* 1 when the library adds +-0.5 before truncating, 0 when it truncates, ROUNDING_UNKNOWN otherwise. */
static int libraryRounding()
{
    static const float64_t probe[3] = {0.75 / 32768.0, -0.75 / 32768.0, 0.25 / 32768.0};
    q15_t out[3] = {0x55, 0x55, 0x55};

    arm_f64_to_q15(probe, out, 3);
    if (out[0] == 0 && out[1] == 0 && out[2] == 0)
    {
        return 0;
    }
    if (out[0] == 1 && out[1] == -1 && out[2] == 0)
    {
        return 1;
    }
    return ROUNDING_UNKNOWN;
}

/* Makes every call of the configuration and appends its outputs to the output pattern. */
template<typename T, typename F>
static void runCalls(int rounding, Client::Pattern<float32_t> &inputs, Client::Pattern<uint32_t> &configs,
                     Client::LocalPattern<T> &output, Client::RefPattern<T> &ref, T *dst, T canary, F kernel)
{
    const float32_t *x = inputs.ptr();
    const uint32_t *cfg = configs.ptr();
    const T *expected = ref.ptr();
    T *out = output.ptr();
    const unsigned long nbRows = configs.nbSamples() / 2;
    unsigned long pos = 0;

    ASSERT_TRUE(rounding != ROUNDING_UNKNOWN);
#if defined(ARM_MATH_ROUNDING)
    ASSERT_TRUE(rounding == 1);
#endif
    ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 2 == 0);
    for (unsigned long r = 0; r < nbRows; r++, cfg += 2)
    {
        const uint32_t n = cfg[0], offset = cfg[1];

        ASSERT_TRUE(n <= MAX_N && offset <= inputs.nbSamples() && n <= inputs.nbSamples() - offset);
        ASSERT_TRUE(pos <= ref.nbSamples() && n <= ref.nbSamples() - pos);
        for (uint32_t i = 0; i < n; i++)
        {
            dst[i] = (T)~expected[pos + i];
        }
        for (uint32_t i = n; i < n + GUARD; i++)
        {
            dst[i] = canary;
        }

        kernel(&x[offset], dst, n);

        for (uint32_t i = n; i < n + GUARD; i++)
        {
            ASSERT_TRUE(dst[i] == canary);
        }
        memcpy(&out[pos], dst, n * sizeof(T));
        pos += n;
    }
    ASSERT_TRUE(pos == ref.nbSamples());
    ASSERT_EMPTY_TAIL(output);
    ASSERT_EQ(output, ref);
}

    void SupportExactF32::test_float_to_q7()
    {
        runCalls(rounding, inputs, configs, outputQ7, refQ7, dstQ7, (q7_t)0x5A,
                 [](const float32_t *src, q7_t *dst, uint32_t n) { arm_float_to_q7(src, dst, n); });
    }

    void SupportExactF32::test_float_to_q15()
    {
        runCalls(rounding, inputs, configs, outputQ15, refQ15, dstQ15, (q15_t)0x5A5A,
                 [](const float32_t *src, q15_t *dst, uint32_t n) { arm_float_to_q15(src, dst, n); });
    }

    void SupportExactF32::test_float_to_q31()
    {
        runCalls(rounding, inputs, configs, outputQ31, refQ31, dstQ31, (q31_t)0x5A5A5A5A,
                 [](const float32_t *src, q31_t *dst, uint32_t n) { arm_float_to_q31(src, dst, n); });
    }

    void SupportExactF32::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)params;
       rounding = libraryRounding();
       const bool half = (rounding == 1);

       inputs.reload(SupportExactF32::INPUTS_F32_ID,mgr);
       configs.reload(SupportExactF32::CONFIGS_U32_ID,mgr);
       switch(id)
       {
        case SupportExactF32::TEST_FLOAT_TO_Q7_1:
          refQ7.reload(half ? SupportExactF32::REF_ROUNDING_Q7_ID : SupportExactF32::REF_Q7_ID,mgr);
          outputQ7.create(refQ7.nbSamples(),SupportExactF32::OUT_ID,mgr);
        break;

        case SupportExactF32::TEST_FLOAT_TO_Q15_2:
          refQ15.reload(half ? SupportExactF32::REF_ROUNDING_Q15_ID : SupportExactF32::REF_Q15_ID,mgr);
          outputQ15.create(refQ15.nbSamples(),SupportExactF32::OUT_ID,mgr);
        break;

        case SupportExactF32::TEST_FLOAT_TO_Q31_3:
          refQ31.reload(half ? SupportExactF32::REF_ROUNDING_Q31_ID : SupportExactF32::REF_Q31_ID,mgr);
          outputQ31.create(refQ31.nbSamples(),SupportExactF32::OUT_ID,mgr);
        break;
       }
    }

    void SupportExactF32::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        switch(id)
        {
         case SupportExactF32::TEST_FLOAT_TO_Q7_1:
           outputQ7.dump(mgr);
         break;

         case SupportExactF32::TEST_FLOAT_TO_Q15_2:
           outputQ15.dump(mgr);
         break;

         case SupportExactF32::TEST_FLOAT_TO_Q31_3:
           outputQ31.dump(mgr);
         break;
        }
    }
