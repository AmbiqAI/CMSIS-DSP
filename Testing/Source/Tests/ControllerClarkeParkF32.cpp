#include "ControllerClarkeParkF32.h"
#include <stdio.h>
#include <math.h>
#include "Error.h"

/*
 * Ambiq: arm_clarke_f32, arm_inv_clarke_f32, arm_park_f32 and arm_inv_park_f32 of
 * Include/dsp/controller_functions.h, and the round trips Clarke then inverse Clarke and Park then inverse
 * Park. PatternGeneration/ControllerClarkePark.py gives the inputs (sin and cos among them, never computed by
 * arm_sin_cos_f32), the float64 references and a bound for each output, derived there:
 * - each output is a sum of two float32 products t1 + t2, the products and the sum each rounded (one product
 *   not, when contracted to an FMA): |error| <= 2u / (1 - 2u) * (|t1| + |t2|), u = 2^-24, plus the distance of
 *   the exact sum from the float64 reference (the float32 constants of Clarke against 1/sqrt(3), 2/sqrt(3)
 *   and sqrt(3)/2);
 * - a round trip carries the first stage's bound through the second, plus the distance of the exact
 *   composition from the identity (|sin^2 + cos^2 - 1| for Park). Its reference is the input;
 * - the bound is 0 for the pass-through outputs and for a round trip whose every product and sum is a float32.
 * The bounds hold for any evaluation order and with or without FMA, so they are the same on every build.
 * Inputs are normal and far from overflow, so flush-to-zero builds compute the same.
 */

/* Between the two stages of a round trip: -ffast-math does not fuse them, so each stage is the header's. */
static volatile float32_t stage[2];

#define CHECK(I, VALUE, EXPECTED)                                                         \
    ASSERT_TRUE(fabs((double)(VALUE) - (double)(EXPECTED)) <= bounds[(I)]);           \
    out[(I)] = (VALUE)

/* Each case takes STRIDE inputs from in; the statements after E1 write x and y, checked against E0 and E1. */
#define CASES(INPUTS, STRIDE, E0, E1, ...)                                                   \
    const float32_t *in = (INPUTS).ptr();                                                    \
    const float64_t *expected = ref.ptr(), *bounds = bound.ptr();                            \
    float32_t *out = output.ptr();                                                           \
                                                                                             \
    (void)expected;                                                                          \
    ASSERT_TRUE(bound.nbSamples() > 0 && 2 * (INPUTS).nbSamples() == (STRIDE) * bound.nbSamples()); \
    for (unsigned long i = 0; i < bound.nbSamples(); i += 2, in += (STRIDE))                \
    {                                                                                        \
        float32_t x, y;                                                                      \
                                                                                             \
        __VA_ARGS__;                                                                         \
        CHECK(i, x, E0);                                                                     \
        CHECK(i + 1, y, E1);                                                                 \
    }                                                                                        \
    ASSERT_EMPTY_TAIL(output)

    void ControllerClarkeParkF32::test_clarke_f32()
    {
        ASSERT_TRUE(ref.nbSamples() == bound.nbSamples());
        CASES(pairs, 2, expected[i], expected[i + 1], arm_clarke_f32(in[0], in[1], &x, &y));
    }

    void ControllerClarkeParkF32::test_inv_clarke_f32()
    {
        ASSERT_TRUE(ref.nbSamples() == bound.nbSamples());
        CASES(pairs, 2, expected[i], expected[i + 1], arm_inv_clarke_f32(in[0], in[1], &x, &y));
    }

    void ControllerClarkeParkF32::test_park_f32()
    {
        ASSERT_TRUE(ref.nbSamples() == bound.nbSamples());
        CASES(quads, 4, expected[i], expected[i + 1], arm_park_f32(in[0], in[1], &x, &y, in[2], in[3]));
    }

    void ControllerClarkeParkF32::test_inv_park_f32()
    {
        ASSERT_TRUE(ref.nbSamples() == bound.nbSamples());
        CASES(quads, 4, expected[i], expected[i + 1], arm_inv_park_f32(in[0], in[1], &x, &y, in[2], in[3]));
    }

    void ControllerClarkeParkF32::test_clarke_round_trip_f32()
    {
        CASES(pairs, 2, in[0], in[1],
              arm_clarke_f32(in[0], in[1], &x, &y); stage[0] = x; stage[1] = y;
              arm_inv_clarke_f32(stage[0], stage[1], &x, &y));
    }

    void ControllerClarkeParkF32::test_park_round_trip_f32()
    {
        CASES(quads, 4, in[0], in[1],
              arm_park_f32(in[0], in[1], &x, &y, in[2], in[3]); stage[0] = x; stage[1] = y;
              arm_inv_park_f32(stage[0], stage[1], &x, &y, in[2], in[3]));
    }

    void ControllerClarkeParkF32::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        /* By test ID: the references (none for a round trip, checked against its input) and the bounds */
        static const int refs[] = {CLARKEREFS_F64_ID, INVCLARKEREFS_F64_ID, PARKREFS_F64_ID, INVPARKREFS_F64_ID, -1, -1};
        static const int bounds[] = {CLARKEBOUNDS_F64_ID, INVCLARKEBOUNDS_F64_ID, PARKBOUNDS_F64_ID, INVPARKBOUNDS_F64_ID,
                                     CLARKEROUNDBOUNDS_F64_ID, PARKROUNDBOUNDS_F64_ID};
        const bool onPairs = id == TEST_CLARKE_F32_1 || id == TEST_INV_CLARKE_F32_2 || id == TEST_CLARKE_ROUND_TRIP_F32_5;

        (void)params;
        (onPairs ? pairs : quads).reload(onPairs ? PAIRS_F32_ID : QUADS_F32_ID,mgr);
        if (refs[id - 1] >= 0)
        {
            ref.reload(refs[id - 1],mgr);
        }
        bound.reload(bounds[id - 1],mgr);
        output.create(bound.nbSamples(),ControllerClarkeParkF32::OUT_F32_ID,mgr);
    }

    void ControllerClarkeParkF32::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
