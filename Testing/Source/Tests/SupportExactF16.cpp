#include "SupportExactF16.h"
#include <stdio.h>
#include <string.h>
#include "Error.h"

/*
 * Ambiq: arm_f16_to_q15 against its scalar path, bit for bit (AMBIQ_PATCHES.md #131). The float16 companion of
 * SupportExactF32: PatternGeneration/SupportExactF16.py computes the references with the model of
 * Regression/run_mve_float_to_q_exact.py, for a library built without and with ARM_MATH_ROUNDING, and
 * libraryRounding() asks the library which it is through arm_f64_to_q15, a plain C kernel that follows the same
 * macro. A library that answers neither way fails the test.
 *
 * Each configuration row is a call: its blockSize and the offset of its first input. The outputs are preset to
 * the complement of their references, so an element that is not written fails, and the GUARD elements after
 * them must stay untouched.
 */

#define GUARD 16U
#define MAX_N 64U
#define CANARY ((q15_t)0x5A5A)
#define ROUNDING_UNKNOWN (-1)

static q15_t dst[MAX_N + GUARD];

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

    void SupportExactF16::test_f16_to_q15()
    {
        const float16_t *x = inputs.ptr();
        const uint32_t *cfg = configs.ptr();
        const q15_t *expected = ref.ptr();
        q15_t *out = output.ptr();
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
                dst[i] = (q15_t)~expected[pos + i];
            }
            for (uint32_t i = n; i < n + GUARD; i++)
            {
                dst[i] = CANARY;
            }

            arm_f16_to_q15(&x[offset], dst, n);

            for (uint32_t i = n; i < n + GUARD; i++)
            {
                ASSERT_TRUE(dst[i] == CANARY);
            }
            memcpy(&out[pos], dst, n * sizeof(q15_t));
            pos += n;
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void SupportExactF16::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)id;
       (void)params;
       rounding = libraryRounding();

       inputs.reload(SupportExactF16::INPUTS_F16_ID,mgr);
       configs.reload(SupportExactF16::CONFIGS_U32_ID,mgr);
       ref.reload(rounding == 1 ? SupportExactF16::REF_ROUNDING_Q15_ID : SupportExactF16::REF_Q15_ID,mgr);
       output.create(ref.nbSamples(),SupportExactF16::OUT_ID,mgr);
    }

    void SupportExactF16::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
