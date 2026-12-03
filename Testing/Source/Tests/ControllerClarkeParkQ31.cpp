#include "ControllerClarkeParkQ31.h"
#include <stdio.h>
#include <stdlib.h>
#include "Error.h"

/*
 * Ambiq: arm_clarke_q31, arm_inv_clarke_q31, arm_park_q31 and arm_inv_park_q31 of
 * Include/dsp/controller_functions.h, and the round trips Clarke then inverse Clarke and Park then inverse
 * Park. PatternGeneration/ControllerClarkePark.py gives the inputs (sin and cos among them, never computed by
 * arm_sin_cos_q31) and the references of a model of the header's arithmetic: each 64-bit product shifted right
 * and kept in 64 bits, the two products of an output added or subtracted in 64 bits and the result saturated
 * once to q31_t. The outputs are compared bit for bit, so they are the same with and without the DSP extension.
 * The inputs sit at and next to 0x7FFFFFFF and 0x80000000, where each product leaves the q31 range and each sum
 * saturates, and where a product leaves the range and its sum does not; the upstream header, which wrapped such
 * a product, and saturating each product before the sum both fail arm_clarke_q31, arm_park_q31 and
 * arm_inv_park_q31.
 *
 * A round trip is compared with its input within a bound derived there from the floors of the shifts and the
 * distance of the composition from the identity; the bound is 0 where no product drops a bit.
 */

#define EXACT(I, VALUE, EXPECTED) ASSERT_EQ((VALUE), (EXPECTED))
#define WITHIN(I, VALUE, EXPECTED) ASSERT_TRUE(llabs((long long)(VALUE) - (EXPECTED)) <= (long long)bounds[(I)])

/* Each case takes STRIDE inputs from in; the statements after E1 write out[i] and out[i + 1], which CHECK
 * compares with E0 and E1. */
#define CASES(INPUTS, STRIDE, CHECK, E0, E1, ...)                                            \
    const q31_t *in = (INPUTS).ptr(), *expected = ref.ptr();                                 \
    const uint32_t *bounds = bound.ptr();                                                    \
    q31_t *out = output.ptr();                                                               \
                                                                                             \
    (void)expected;                                                                          \
    (void)bounds;                                                                            \
    ASSERT_TRUE(output.nbSamples() > 0 && 2 * (INPUTS).nbSamples() == (STRIDE) * output.nbSamples()); \
    for (unsigned long i = 0; i < output.nbSamples(); i += 2, in += (STRIDE))              \
    {                                                                                        \
        __VA_ARGS__;                                                                         \
        CHECK(i, out[i], E0);                                                                \
        CHECK(i + 1, out[i + 1], E1);                                                        \
    }                                                                                        \
    ASSERT_EMPTY_TAIL(output)

    void ControllerClarkeParkQ31::test_clarke_q31()
    {
        CASES(pairs, 2, EXACT, expected[i], expected[i + 1], arm_clarke_q31(in[0], in[1], &out[i], &out[i + 1]));
    }

    void ControllerClarkeParkQ31::test_inv_clarke_q31()
    {
        CASES(pairs, 2, EXACT, expected[i], expected[i + 1], arm_inv_clarke_q31(in[0], in[1], &out[i], &out[i + 1]));
    }

    void ControllerClarkeParkQ31::test_park_q31()
    {
        CASES(quads, 4, EXACT, expected[i], expected[i + 1],
              arm_park_q31(in[0], in[1], &out[i], &out[i + 1], in[2], in[3]));
    }

    void ControllerClarkeParkQ31::test_inv_park_q31()
    {
        CASES(quads, 4, EXACT, expected[i], expected[i + 1],
              arm_inv_park_q31(in[0], in[1], &out[i], &out[i + 1], in[2], in[3]));
    }

    void ControllerClarkeParkQ31::test_clarke_round_trip_q31()
    {
        q31_t alpha, beta;

        CASES(pairs, 2, WITHIN, in[0], in[1],
              arm_clarke_q31(in[0], in[1], &alpha, &beta);
              arm_inv_clarke_q31(alpha, beta, &out[i], &out[i + 1]));
    }

    void ControllerClarkeParkQ31::test_park_round_trip_q31()
    {
        q31_t d, q;

        CASES(quads, 4, WITHIN, in[0], in[1],
              arm_park_q31(in[0], in[1], &d, &q, in[2], in[3]);
              arm_inv_park_q31(d, q, &out[i], &out[i + 1], in[2], in[3]));
    }

    void ControllerClarkeParkQ31::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        /* By test ID: the inputs, and the references or (for a round trip, checked against its input) the bounds */
        static const int inputs[] = {PAIRS_Q31_ID, PAIRS_Q31_ID, QUADS_Q31_ID, QUADS_Q31_ID, ROUNDPAIRS_Q31_ID,
                                     ROUNDQUADS_Q31_ID};
        static const int refs[] = {CLARKEREFS_Q31_ID, INVCLARKEREFS_Q31_ID, PARKREFS_Q31_ID, INVPARKREFS_Q31_ID};
        static const int bounds[] = {CLARKEROUNDBOUNDS_U32_ID, PARKROUNDBOUNDS_U32_ID};
        const bool onPairs = id == TEST_CLARKE_Q31_1 || id == TEST_INV_CLARKE_Q31_2 || id == TEST_CLARKE_ROUND_TRIP_Q31_5;

        (void)params;
        (onPairs ? pairs : quads).reload(inputs[id - 1],mgr);
        if (id <= TEST_INV_PARK_Q31_4)
        {
            ref.reload(refs[id - 1],mgr);
            output.create(ref.nbSamples(),ControllerClarkeParkQ31::OUT_Q31_ID,mgr);
        }
        else
        {
            bound.reload(bounds[id - TEST_CLARKE_ROUND_TRIP_Q31_5],mgr);
            output.create(bound.nbSamples(),ControllerClarkeParkQ31::OUT_Q31_ID,mgr);
        }
    }

    void ControllerClarkeParkQ31::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
