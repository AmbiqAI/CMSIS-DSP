#include "FirExactQ15.h"
#include <stdio.h>
#include <string.h>
#include "Error.h"

/*
 * Ambiq: arm_fir_q15 against its plain C path, bit for bit (AMBIQ_PATCHES.md, the Helium Q15 and Q7 FIR row).
 * PatternGeneration/FirExactQ15Q7.py computes the references with the plain C arithmetic in Python integers, so
 * every variant, Helium or not, must match them exactly.
 *
 * Each configuration row gives numTaps, blockSize and the input and coefficient offsets in the shared pools. A
 * case initializes an instance and makes two calls on it with a zero-length call between them, so the state
 * carried between calls is checked. The state, of its documented length, and the output sit between guard
 * words that must stay untouched, and the input must keep its values. Testing/Regression/
 * run_mve_fir_q15_q7_exact.py checks the same kernels for reads outside their buffers, which guard words do not
 * show.
 */

#define GUARD 128U
#define MAX_IO 128U
#define MAX_COEFS 176U
#define MAX_STATE 192U
#define LANES 8U
#define CANARY ((q15_t)0x5A5A)
/* Another value around the input, so that samples copied from past its end do not pass for guard words. */
#define INPUT_FILL ((q15_t)0x3C3C)

alignas(16) static q15_t coefBuf[MAX_COEFS];
alignas(16) static q15_t stateBuf[GUARD + MAX_STATE + GUARD];
alignas(16) static q15_t inBuf[GUARD + MAX_IO + GUARD];
alignas(16) static q15_t outBuf[GUARD + MAX_IO + GUARD];
static q15_t outSnap[GUARD + MAX_IO + GUARD];
static q15_t stateSnap[GUARD + MAX_STATE + GUARD];

static void fill(q15_t *p, uint32_t n, q15_t v)
{
    for (uint32_t i = 0; i < n; i++)
    {
        p[i] = v;
    }
}

    void FirExactQ15::test_fir_q15()
    {
        const uint32_t *cfg = configs.ptr();
        const unsigned long nbRows = configs.nbSamples() / 4;
        q15_t *out = output.ptr();
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 4 == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 4)
        {
            const uint32_t numTaps = cfg[0], n = cfg[1], xo = cfg[2], co = cfg[3];
            arm_fir_instance_q15 S;

            ASSERT_TRUE(n >= 1U && 2U * n <= MAX_IO && numTaps >= 1U && numTaps <= MAX_COEFS - LANES);
            /* The state length documented for ARM_MATH_LOOPUNROLL, one more than without it: the library's
               build options are not visible here, and with it arm_fir_init_q15 clears that many samples. */
            const uint32_t stateLen = numTaps + n;
            ASSERT_TRUE(stateLen <= MAX_STATE);
            ASSERT_TRUE(xo <= inputs.nbSamples() && 2U * n <= inputs.nbSamples() - xo);
            ASSERT_TRUE(co <= coefs.nbSamples() && numTaps <= coefs.nbSamples() - co);

            /* The Helium kernel reads whole vectors of coefficients: the unused ones are zero. */
            memset(coefBuf, 0, sizeof(coefBuf));
            memcpy(coefBuf, coefs.ptr() + co, numTaps * sizeof(q15_t));
            fill(stateBuf, GUARD + MAX_STATE + GUARD, CANARY);
            fill(inBuf, GUARD + MAX_IO + GUARD, INPUT_FILL);
            memcpy(&inBuf[GUARD], inputs.ptr() + xo, 2U * n * sizeof(q15_t));
            fill(outBuf, GUARD + MAX_IO + GUARD, CANARY);

            ASSERT_TRUE(arm_fir_init_q15(&S, (uint16_t)numTaps, coefBuf, &stateBuf[GUARD], n) == ARM_MATH_SUCCESS);
            arm_fir_q15(&S, &inBuf[GUARD], &outBuf[GUARD], n);
            /* A call with blockSize 0 changes neither the state nor the output buffer. */
            memcpy(outSnap, outBuf, sizeof(outBuf));
            memcpy(stateSnap, stateBuf, sizeof(stateBuf));
            arm_fir_q15(&S, &inBuf[GUARD + n], &outBuf[GUARD + n], 0U);
            ASSERT_TRUE(memcmp(outSnap, outBuf, sizeof(outBuf)) == 0);
            ASSERT_TRUE(memcmp(stateSnap, stateBuf, sizeof(stateBuf)) == 0);
            arm_fir_q15(&S, &inBuf[GUARD + n], &outBuf[GUARD + n], n);

            for (uint32_t i = 0; i < GUARD; i++)
            {
                ASSERT_TRUE(outBuf[i] == CANARY && outBuf[GUARD + 2U * n + i] == CANARY);
                ASSERT_TRUE(stateBuf[i] == CANARY && stateBuf[GUARD + stateLen + i] == CANARY);
            }
            ASSERT_TRUE(memcmp(&inBuf[GUARD], inputs.ptr() + xo, 2U * n * sizeof(q15_t)) == 0);
            ASSERT_TRUE(pos <= output.nbSamples() && 2U * n <= output.nbSamples() - pos);
            memcpy(&out[pos], &outBuf[GUARD], 2U * n * sizeof(q15_t));
            pos += 2U * n;
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void FirExactQ15::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)id;
       (void)params;
       inputs.reload(FirExactQ15::INPUTS_Q15_ID,mgr);
       coefs.reload(FirExactQ15::COEFS_Q15_ID,mgr);
       configs.reload(FirExactQ15::FIRCONFIGS_U32_ID,mgr);
       ref.reload(FirExactQ15::FIRREFS_Q15_ID,mgr);
       output.create(ref.nbSamples(),FirExactQ15::OUT_Q15_ID,mgr);
    }

    void FirExactQ15::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
