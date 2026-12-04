#include "TransformRFFTFixedQ31.h"
#include <string.h>
#include "Error.h"

#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
#define FWD_OUT(n) ((n) + 2U)
#else
#define FWD_OUT(n) (2U * (n))
#endif

/*
 * Ambiq: the per-size initialisers arm_rfft_init_{32..8192}_q31 (AMBIQ_PATCHES.md #7) against the generic
 * arm_rfft_init_q31. Same checks and row layouts as TransformRFFTFixedQ15.cpp; every comparison is exact.
 */

#if !defined(ARM_MATH_NEON)

#define MAX_N 8192U
#define POOL (MAX_N + 2U)
#define SRC_LEN (MAX_N + 2U + 8U)
#define DST_LEN (2U * MAX_N + 8U)
#define CANARY ((q31_t)0x5A5A5A5A)
#define FULL_SCALE_LSB 32

static q31_t srcGeneric[SRC_LEN], srcFixed[SRC_LEN], dstGeneric[DST_LEN], dstFixed[DST_LEN];

static uint32_t fnv1a(const q31_t *p, uint32_t n)
{
    uint32_t h = 2166136261U;
    for (uint32_t i = 0; i < n; i++)
    {
        h = (h ^ (uint32_t)p[i]) * 16777619U;
    }
    return h;
}

/* Words in [from, to) that differ between a and b, or from the canary when b is NULL. */
static q31_t differ(const q31_t *a, const q31_t *b, uint32_t from, uint32_t to)
{
    q31_t d = 0;
    for (uint32_t i = from; i < to; i++)
    {
        d += (a[i] != (b ? b[i] : CANARY)) ? 1 : 0;
    }
    return d;
}

#endif /* !ARM_MATH_NEON */

    void TransformRFFTFixedQ31::test_rfft_fixed_init_q31()
    {
#if !defined(ARM_MATH_NEON)
        const uint32_t *cfg = configs.ptr();
        const unsigned long nbRows = configs.nbSamples() / 3;
        q31_t *out = output.ptr();

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 3 == 0 && ref.nbSamples() == nbRows * 11);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 3, out += 11)
        {
            const uint32_t n = cfg[0];
            arm_rfft_instance_q31 generic, fixed;
            q31_t coefs = 0;

            ASSERT_TRUE(n >= 32U && n <= MAX_N);
            memset(&generic, 0, sizeof(generic));
            memset(&fixed, 0, sizeof(fixed));
            const arm_status gs = arm_rfft_init_q31(&generic, n, cfg[1], cfg[2]);
            const arm_status fs = fixedInit(&fixed, n, cfg[1], cfg[2]);
            ASSERT_TRUE(gs == ARM_MATH_SUCCESS);
            for (uint32_t i = 0; i < n; i++)
            {
                const uint32_t m = (i & ~1U) * generic.twidCoefRModifier + (i & 1U);
                coefs += (fixed.pTwiddleAReal[i] != generic.pTwiddleAReal[m]) + (fixed.pTwiddleBReal[i] != generic.pTwiddleBReal[m]);
            }
            /* Everything but the compact tables and their modifier must equal the generic instance, padding included. */
            arm_rfft_instance_q31 same;
            memcpy(&same, &fixed, sizeof(same));
            same.pTwiddleAReal = generic.pTwiddleAReal;
            same.pTwiddleBReal = generic.pTwiddleBReal;
            same.twidCoefRModifier = generic.twidCoefRModifier;
            out[0] = fs;
            out[1] = (q31_t)fixed.fftLenReal;
            out[2] = fixed.ifftFlagR;
            out[3] = fixed.bitReverseFlagR;
            out[4] = (q31_t)fixed.twidCoefRModifier;
            out[5] = (q31_t)generic.twidCoefRModifier;
            out[6] = (fs != gs) + (memcmp(&same, &generic, sizeof(generic)) != 0);
            out[7] = coefs;
            out[8] = (fixed.pTwiddleAReal[n] != 0) + (fixed.pTwiddleAReal[n + 1U] != 0)
                   + (fixed.pTwiddleBReal[n] != 0) + (fixed.pTwiddleBReal[n + 1U] != 0);
            out[9] = (q31_t)fnv1a(fixed.pTwiddleAReal, n);
            out[10] = (q31_t)fnv1a(fixed.pTwiddleBReal, n);
        }
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
#endif
    }

    void TransformRFFTFixedQ31::test_rfft_fixed_q31()
    {
#if !defined(ARM_MATH_NEON)
        const uint32_t *cfg = configs.ptr();
        const q31_t *x = inputs.ptr();
        const unsigned long nbRows = configs.nbSamples() / 4;
        q31_t *out = output.ptr();

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 4 == 0 && ref.nbSamples() == nbRows * 3);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 4, out += 3)
        {
            const uint32_t n = cfg[0], ifft = cfg[1], bitrev = cfg[2], set = cfg[3];
            /* The forward transform reads n samples and writes 2 n (N + 2 on the handwritten Helium path,
               Documentation/Doxygen/src/transformbuffers.md); the inverse reads n + 2 and writes n. */
            const uint32_t nIn = ifft ? n + 2U : n, nOut = ifft ? n : FWD_OUT(n);
            arm_rfft_instance_q31 generic, fixed;

            ASSERT_TRUE(n >= 32U && n <= MAX_N && set < inputs.nbSamples() / POOL);
            for (uint32_t i = 0; i < SRC_LEN; i++)
            {
                srcGeneric[i] = srcFixed[i] = (i < nIn) ? x[set * POOL + i] : CANARY;
            }
            for (uint32_t i = 0; i < DST_LEN; i++)
            {
                dstGeneric[i] = dstFixed[i] = CANARY;
            }
            ASSERT_TRUE(arm_rfft_init_q31(&generic, n, ifft, bitrev) == ARM_MATH_SUCCESS);
            ASSERT_TRUE(fixedInit(&fixed, n, ifft, bitrev) == ARM_MATH_SUCCESS);

            arm_rfft_q31(&generic, srcGeneric, dstGeneric);
            arm_rfft_q31(&fixed, srcFixed, dstFixed);

            out[0] = differ(dstGeneric, dstFixed, 0, DST_LEN);
            out[1] = differ(srcGeneric, srcFixed, 0, SRC_LEN);
            out[2] = differ(dstGeneric, NULL, nOut, DST_LEN) + differ(srcGeneric, NULL, nIn, SRC_LEN);
        }
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
#endif
    }

    /* A full-scale DC or Nyquist input gives a full-scale bin 0 or bin n / 2: the sum or difference of two full-scale
       values must not overflow. FULL_SCALE_LSB covers the transform's own rounding. */
    void TransformRFFTFixedQ31::test_rfft_full_scale_q31()
    {
#if !defined(ARM_MATH_NEON)
        for (uint32_t n = 32U; n <= MAX_N; n *= 2U)
        {
            for (uint32_t nyquist = 0U; nyquist < 2U; nyquist++)
            {
                arm_rfft_instance_q31 S;

                ASSERT_TRUE(arm_rfft_init_q31(&S, n, 0U, 1U) == ARM_MATH_SUCCESS);
                for (uint32_t i = 0U; i < n; i++)
                {
                    srcGeneric[i] = (nyquist && (i & 1U)) ? INT32_MIN : INT32_MAX;
                }
                arm_rfft_q31(&S, srcGeneric, dstGeneric);
                for (uint32_t i = 0U; i < n + 2U; i++)
                {
                    const q63_t expected = (i == (nyquist ? n : 0U)) ? INT32_MAX : 0;
                    const q63_t error = dstGeneric[i] - expected;

                    ASSERT_TRUE(error >= -FULL_SCALE_LSB && error <= FULL_SCALE_LSB);
                }
            }
        }
#endif
    }

    void TransformRFFTFixedQ31::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)params;
#if !defined(ARM_MATH_NEON)
        /* setUp names the per-size initialisers, which is how Testing/coverage/inventory.py maps them here. */
        fixedInit = [](arm_rfft_instance_q31 *S, uint32_t n, uint32_t ifft, uint32_t bitrev)
        {
            switch (n)
            {
                case 32U: return arm_rfft_init_32_q31(S, ifft, bitrev);
                case 64U: return arm_rfft_init_64_q31(S, ifft, bitrev);
                case 128U: return arm_rfft_init_128_q31(S, ifft, bitrev);
                case 256U: return arm_rfft_init_256_q31(S, ifft, bitrev);
                case 512U: return arm_rfft_init_512_q31(S, ifft, bitrev);
                case 1024U: return arm_rfft_init_1024_q31(S, ifft, bitrev);
                case 2048U: return arm_rfft_init_2048_q31(S, ifft, bitrev);
                case 4096U: return arm_rfft_init_4096_q31(S, ifft, bitrev);
                case 8192U: return arm_rfft_init_8192_q31(S, ifft, bitrev);
                default: return ARM_MATH_ARGUMENT_ERROR;
            }
        };
#endif
        switch(id)
        {
            case TransformRFFTFixedQ31::TEST_RFFT_FULL_SCALE_Q31_3:
               output.create(1,TransformRFFTFixedQ31::OUT_S32_ID,mgr);
            return;
            case TransformRFFTFixedQ31::TEST_RFFT_FIXED_INIT_Q31_1:
               configs.reload(TransformRFFTFixedQ31::INITCONFIGS_U32_ID,mgr);
               ref.reload(TransformRFFTFixedQ31::INITREFS_S32_ID,mgr);
            break;
            case TransformRFFTFixedQ31::TEST_RFFT_FIXED_Q31_2:
               inputs.reload(TransformRFFTFixedQ31::INPUTS_Q31_ID,mgr);
               configs.reload(TransformRFFTFixedQ31::CONFIGS_U32_ID,mgr);
               ref.reload(TransformRFFTFixedQ31::REFS_S32_ID,mgr);
            break;
        }
        output.create(ref.nbSamples(),TransformRFFTFixedQ31::OUT_S32_ID,mgr);
    }

    void TransformRFFTFixedQ31::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
