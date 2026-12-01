#include "FilterExactQ15.h"
#include <stdio.h>
#include <string.h>
#include "Error.h"

/*
 * Ambiq: arm_biquad_cascade_df1_q15 against its plain C path, bit for bit, at every blockSize
 * (AMBIQ_PATCHES.md #130). PatternGeneration/FilterExactQ15.py takes the cases and the references from the model
 * of Regression/run_mve_biquad_q15_exact.py, the plain C arithmetic in Python integers, so every variant,
 * Helium or not, must match them exactly.
 *
 * Each configuration row names its input, coefficient and state offsets in the shared pools. A case
 * initializes an instance, loads a nonzero state when the row asks for one, and makes a call, a call with
 * blockSize 0 and a second call; its outputs and its final state are compared. Every buffer sits between
 * guard words that must stay as they are, and the kernel must change neither its input nor its coefficients.
 */

#define GUARD 8U
#define MAX_IO 128U
#define MAX_STAGES 3U
#define MAX_COEFS (6U * MAX_STAGES)
#define MAX_STATE (4U * MAX_STAGES)
#define CANARY ((q15_t)0x5A5A)
#define ROW 7U

static q15_t coefBuf[GUARD + MAX_COEFS + GUARD];
static q15_t stateBuf[GUARD + MAX_STATE + GUARD];
static q15_t inBuf[GUARD + MAX_IO + GUARD];
static q15_t outBuf[GUARD + MAX_IO + GUARD];
static q15_t outSnap[GUARD + MAX_IO + GUARD];
static q15_t stateSnap[GUARD + MAX_STATE + GUARD];

static void fill(q15_t *p, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
    {
        p[i] = CANARY;
    }
}

/* The words before and after the len words of a guarded buffer are untouched. */
static void checkGuards(const q15_t *buf, uint32_t len)
{
    for (uint32_t i = 0; i < GUARD; i++)
    {
        ASSERT_TRUE(buf[i] == CANARY);
        ASSERT_TRUE(buf[GUARD + len + i] == CANARY);
    }
}

    void FilterExactQ15::test_biquad_cascade_df1_q15()
    {
        const uint32_t *cfg = configs.ptr();
        const q15_t *x = inputs.ptr();
        const q15_t *c = coefs.ptr();
        const unsigned long nbRows = configs.nbSamples() / ROW;
        const unsigned long nbX = inputs.nbSamples(), nbC = coefs.nbSamples(), nbOut = output.nbSamples();
        q15_t *out = output.ptr();
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % ROW == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += ROW)
        {
            const uint32_t stages = cfg[0], postShift = cfg[1], n = cfg[2], seeded = cfg[3];
            const uint32_t xo = cfg[4], co = cfg[5], so = cfg[6];
            arm_biquad_casd_df1_inst_q15 S;

            ASSERT_TRUE(stages >= 1U && stages <= MAX_STAGES && postShift <= 15U && seeded <= 1U);
            ASSERT_TRUE(2U * n <= MAX_IO && xo <= nbX && 2U * n <= nbX - xo);
            ASSERT_TRUE(co <= nbC && 6U * stages <= nbC - co && so <= nbX && 4U * stages <= nbX - so);
            ASSERT_TRUE(pos <= nbOut && 2U * n + 4U * stages <= nbOut - pos);

            fill(coefBuf, sizeof(coefBuf) / sizeof(coefBuf[0]));
            fill(stateBuf, sizeof(stateBuf) / sizeof(stateBuf[0]));
            fill(inBuf, sizeof(inBuf) / sizeof(inBuf[0]));
            fill(outBuf, sizeof(outBuf) / sizeof(outBuf[0]));
            memcpy(&coefBuf[GUARD], &c[co], 6U * stages * sizeof(q15_t));
            memcpy(&inBuf[GUARD], &x[xo], 2U * n * sizeof(q15_t));

            arm_biquad_cascade_df1_init_q15(&S, (uint8_t)stages, &coefBuf[GUARD], &stateBuf[GUARD], (int8_t)postShift);
            if (seeded != 0U)
            {
                memcpy(&stateBuf[GUARD], &x[so], 4U * stages * sizeof(q15_t));
            }

            arm_biquad_cascade_df1_q15(&S, &inBuf[GUARD], &outBuf[GUARD], n);
            /* A call with blockSize 0 changes neither the state nor the output buffer. */
            memcpy(outSnap, outBuf, sizeof(outBuf));
            memcpy(stateSnap, stateBuf, sizeof(stateBuf));
            arm_biquad_cascade_df1_q15(&S, &inBuf[GUARD + n], &outBuf[GUARD + n], 0U);
            ASSERT_TRUE(memcmp(outSnap, outBuf, sizeof(outBuf)) == 0);
            ASSERT_TRUE(memcmp(stateSnap, stateBuf, sizeof(stateBuf)) == 0);
            arm_biquad_cascade_df1_q15(&S, &inBuf[GUARD + n], &outBuf[GUARD + n], n);

            checkGuards(outBuf, 2U * n);
            checkGuards(stateBuf, 4U * stages);
            checkGuards(coefBuf, 6U * stages);
            checkGuards(inBuf, 2U * n);
            ASSERT_TRUE(memcmp(&coefBuf[GUARD], &c[co], 6U * stages * sizeof(q15_t)) == 0);
            ASSERT_TRUE(memcmp(&inBuf[GUARD], &x[xo], 2U * n * sizeof(q15_t)) == 0);

            memcpy(&out[pos], &outBuf[GUARD], 2U * n * sizeof(q15_t));
            pos += 2U * n;
            memcpy(&out[pos], &stateBuf[GUARD], 4U * stages * sizeof(q15_t));
            pos += 4U * stages;
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void FilterExactQ15::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)params;
       (void)id;
       inputs.reload(FilterExactQ15::INPUTS_Q15_ID,mgr);
       coefs.reload(FilterExactQ15::COEFS_Q15_ID,mgr);
       configs.reload(FilterExactQ15::BIQUADCONFIGS_U32_ID,mgr);
       ref.reload(FilterExactQ15::BIQUADREFS_Q15_ID,mgr);
       output.create(ref.nbSamples(),FilterExactQ15::OUT_Q15_ID,mgr);
    }

    void FilterExactQ15::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
