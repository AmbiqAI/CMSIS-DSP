#include "FilterExactQ31.h"
#include <stdio.h>
#include <string.h>
#include "Error.h"

/*
 * Ambiq: the Helium paths of arm_fir_q31, arm_fir_interpolate_q31 and arm_biquad_cascade_df1_q31 against their
 * scalar paths, bit for bit (AMBIQ_PATCHES.md #109). PatternGeneration/FilterExactQ31.py computes the references
 * with the scalar arithmetic in Python integers, so every variant, Helium or not, must match them exactly.
 *
 * Each configuration row names its input and coefficient offsets in the shared pools. A case initializes an
 * instance and makes two calls on it, so the state carried between calls is checked. Inputs and outputs sit
 * between guard words: the Helium kernels read a few words around their buffers, and must write none outside.
 */

#define GUARD 8U
#define MAX_IO 128U
#define MAX_COEFS 128U
#define MAX_STATE 256U
#define CANARY ((q31_t)0x5A5A5A5A)

alignas(16) static q31_t coefBuf[MAX_COEFS];
alignas(16) static q31_t stateBuf[MAX_STATE];
alignas(16) static q31_t inBuf[GUARD + MAX_IO + GUARD];
alignas(16) static q31_t outBuf[GUARD + MAX_IO + GUARD];
static q31_t outSnap[GUARD + MAX_IO + GUARD];
static q31_t stateSnap[MAX_STATE];

static void fill(q31_t *p, uint32_t n, q31_t v)
{
    for (uint32_t i = 0; i < n; i++)
    {
        p[i] = v;
    }
}

/* Copies the case's coefficients (zero-padded, as the Helium FIR needs) and inputs into the guarded buffers. */
static void prepare(const q31_t *x, uint32_t nbX, uint32_t xo, uint32_t nIn,
                    const q31_t *c, uint32_t nbC, uint32_t co, uint32_t nCoefs)
{
    ASSERT_TRUE(nIn >= 1U && nIn <= MAX_IO && xo <= nbX && nIn <= nbX - xo);
    ASSERT_TRUE(nCoefs >= 1U && nCoefs <= MAX_COEFS && co <= nbC && nCoefs <= nbC - co);
    memset(coefBuf, 0, sizeof(coefBuf));
    memcpy(coefBuf, &c[co], nCoefs * sizeof(q31_t));
    fill(stateBuf, MAX_STATE, (q31_t)0xA5A5A5A5);
    fill(inBuf, GUARD + MAX_IO + GUARD, CANARY);
    memcpy(&inBuf[GUARD], &x[xo], nIn * sizeof(q31_t));
    fill(outBuf, GUARD + MAX_IO + GUARD, CANARY);
}

/* Checks the guard words and appends the case's outputs to the output pattern. */
static void collect(q31_t *out, unsigned long nbOut, unsigned long *pos, uint32_t len)
{
    ASSERT_TRUE(len <= MAX_IO);
    for (uint32_t i = 0; i < GUARD; i++)
    {
        ASSERT_TRUE(outBuf[i] == CANARY);
        ASSERT_TRUE(outBuf[GUARD + len + i] == CANARY);
    }
    ASSERT_TRUE(*pos <= nbOut && len <= nbOut - *pos);
    memcpy(&out[*pos], &outBuf[GUARD], len * sizeof(q31_t));
    *pos += len;
}

    void FilterExactQ31::test_fir_q31()
    {
        const uint32_t *cfg = configs.ptr();
        const unsigned long nbRows = configs.nbSamples() / 4;
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 4 == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 4)
        {
            const uint32_t numTaps = cfg[0], n = cfg[1], xo = cfg[2], co = cfg[3];
            arm_fir_instance_q31 S;

            ASSERT_TRUE(n >= 1U && n <= MAX_IO / 2U && numTaps >= 1U && numTaps <= 0xFFFFU);
            ASSERT_TRUE(numTaps + n - 1U + 2U * ((n + 3U) & ~3U) <= MAX_STATE);
            prepare(inputs.ptr(), inputs.nbSamples(), xo, 2U * n, coefs.ptr(), coefs.nbSamples(), co, numTaps);

            arm_fir_init_q31(&S, (uint16_t)numTaps, coefBuf, stateBuf, n);
            arm_fir_q31(&S, &inBuf[GUARD], &outBuf[GUARD], n);
            arm_fir_q31(&S, &inBuf[GUARD + n], &outBuf[GUARD + n], n);

            collect(output.ptr(), output.nbSamples(), &pos, 2U * n);
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void FilterExactQ31::test_fir_interpolate_q31()
    {
        const uint32_t *cfg = configs.ptr();
        const unsigned long nbRows = configs.nbSamples() / 5;
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 5 == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 5)
        {
            const uint32_t L = cfg[0], phaseLength = cfg[1], n = cfg[2], xo = cfg[3], co = cfg[4];
            arm_fir_interpolate_instance_q31 S;

            ASSERT_TRUE(L >= 1U && L <= 0xFFU && phaseLength >= 1U && n >= 1U);
            ASSERT_TRUE(phaseLength <= MAX_COEFS / L && 2U * n <= MAX_IO / L);
            ASSERT_TRUE(n + phaseLength - 1U <= MAX_STATE);
            prepare(inputs.ptr(), inputs.nbSamples(), xo, 2U * n, coefs.ptr(), coefs.nbSamples(), co,
                    L * phaseLength);

            ASSERT_TRUE(arm_fir_interpolate_init_q31(&S, (uint8_t)L, (uint16_t)(L * phaseLength), coefBuf, stateBuf, n)
                        == ARM_MATH_SUCCESS);
            arm_fir_interpolate_q31(&S, &inBuf[GUARD], &outBuf[GUARD], n);
            arm_fir_interpolate_q31(&S, &inBuf[GUARD + n], &outBuf[GUARD + n * L], n);

            collect(output.ptr(), output.nbSamples(), &pos, 2U * n * L);
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void FilterExactQ31::test_biquad_cascade_df1_q31()
    {
        const uint32_t *cfg = configs.ptr();
        const unsigned long nbRows = configs.nbSamples() / 5;
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 5 == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 5)
        {
            const uint32_t stages = cfg[0], postShift = cfg[1], n = cfg[2], xo = cfg[3], co = cfg[4];
            arm_biquad_casd_df1_inst_q31 S;

            ASSERT_TRUE(stages >= 1U && 4U * stages <= MAX_STATE && postShift <= 31U);
            ASSERT_TRUE(n >= 1U && n <= MAX_IO / 2U);
            prepare(inputs.ptr(), inputs.nbSamples(), xo, 2U * n, coefs.ptr(), coefs.nbSamples(), co, 5U * stages);

            arm_biquad_cascade_df1_init_q31(&S, (uint8_t)stages, coefBuf, stateBuf, (int8_t)postShift);
            arm_biquad_cascade_df1_q31(&S, &inBuf[GUARD], &outBuf[GUARD], n);
            /* A call with blockSize 0 changes neither the state nor the output buffer. */
            memcpy(outSnap, outBuf, sizeof(outBuf));
            memcpy(stateSnap, stateBuf, sizeof(stateBuf));
            arm_biquad_cascade_df1_q31(&S, &inBuf[GUARD + n], &outBuf[GUARD + n], 0U);
            ASSERT_TRUE(memcmp(outSnap, outBuf, sizeof(outBuf)) == 0);
            ASSERT_TRUE(memcmp(stateSnap, stateBuf, sizeof(stateBuf)) == 0);
            arm_biquad_cascade_df1_q31(&S, &inBuf[GUARD + n], &outBuf[GUARD + n], n);

            collect(output.ptr(), output.nbSamples(), &pos, 2U * n);
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void FilterExactQ31::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)params;
       inputs.reload(FilterExactQ31::INPUTS_Q31_ID,mgr);
       coefs.reload(FilterExactQ31::COEFS_Q31_ID,mgr);
       switch(id)
       {
        case FilterExactQ31::TEST_FIR_Q31_1:
          configs.reload(FilterExactQ31::FIRCONFIGS_U32_ID,mgr);
          ref.reload(FilterExactQ31::FIRREFS_Q31_ID,mgr);
        break;

        case FilterExactQ31::TEST_FIR_INTERPOLATE_Q31_2:
          configs.reload(FilterExactQ31::INTERPCONFIGS_U32_ID,mgr);
          ref.reload(FilterExactQ31::INTERPREFS_Q31_ID,mgr);
        break;

        case FilterExactQ31::TEST_BIQUAD_CASCADE_DF1_Q31_3:
          configs.reload(FilterExactQ31::BIQUADCONFIGS_U32_ID,mgr);
          ref.reload(FilterExactQ31::BIQUADREFS_Q31_ID,mgr);
        break;
       }
       output.create(ref.nbSamples(),FilterExactQ31::OUT_Q31_ID,mgr);
    }

    void FilterExactQ31::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
