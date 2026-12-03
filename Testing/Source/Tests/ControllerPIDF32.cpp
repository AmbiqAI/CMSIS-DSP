#include "ControllerPIDF32.h"
#include <string.h>
#include <math.h>
#include "Error.h"

/*
 * Ambiq: arm_pid_init_f32, arm_pid_reset_f32 and arm_pid_f32 against PatternGeneration/ControllerPID.py (see
 * there). The init test records A0, A1, A2 and the state after each arm_pid_init_f32 call, exactly: the gains
 * are small integers times powers of two, so the sums are exact in any order. A configuration row of the
 * sequence test, (op, gain row, input offset, n), calls arm_pid_init_f32 with resetStateFlag op or
 * arm_pid_reset_f32 (op 2), checks the state, then the outputs of arm_pid_f32 on n inputs, the state carried.
 *
 * Bound against the float64 reference: a call rounds each of its four terms at most four times (a product and
 * three additions, in any order, with or without FMA): gamma_4 = 4u / (1 - 4u) times
 * S = |A0 x[n]| + |A1 x[n-1]| + |A2 x[n-2]| + |y[n-1]|, u = 2^-24; 5u S also covers the float64 model. y[n-1]
 * passes its error on unscaled, so the bound adds 5u S per call and restarts at zero with the state; rounding
 * the reference to float32 adds 2^-23 |ref|. x[n-1] and x[n-2] are copies: exact.
 */

#define STEP_ERROR (5.0 / 16777216.0)
#define REF_ERROR (1.0 / 8388608.0)

static bool near(float32_t got, float32_t expected, double bound)
{
    return fabs((double)got - (double)expected) <= bound + REF_ERROR * fabs((double)expected);
}

    void ControllerPIDF32::test_pid_init_f32()
    {
        const float32_t *g = gains.ptr();
        float32_t *out = output.ptr();

        ASSERT_TRUE(gains.nbSamples() % 3 == 0 && ref.nbSamples() == 4 * gains.nbSamples());
        for (unsigned long r = 0; r < gains.nbSamples() / 3; r++, g += 3)
        {
            for (int32_t flag = 0; flag < 2; flag++, out += 6)
            {
                arm_pid_instance_f32 S;

                memset(&S, 0, sizeof(S));
                S.Kp = g[0]; S.Ki = g[1]; S.Kd = g[2];
                memcpy(S.state, inputs.ptr(), sizeof(S.state));
                arm_pid_init_f32(&S, flag);
                out[0] = S.A0; out[1] = S.A1; out[2] = S.A2;
                memcpy(&out[3], S.state, sizeof(S.state));
            }
        }
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void ControllerPIDF32::test_pid_f32()
    {
        const uint32_t *cfg = configs.ptr();
        const float32_t *expected = ref.ptr();
        float32_t *out = output.ptr();
        double bound = 0.0;
        arm_pid_instance_f32 S;

        memset(&S, 0, sizeof(S));
        for (unsigned long r = 0; r < configs.nbSamples() / 4; r++, cfg += 4)
        {
            const uint32_t op = cfg[0], row = cfg[1], n = cfg[3];
            const float32_t *x = inputs.ptr() + cfg[2], *g = gains.ptr() + 3 * row;

            ASSERT_TRUE(op <= 2 && row < gains.nbSamples() / 3 && cfg[2] + n <= inputs.nbSamples());
            ASSERT_TRUE(out + 3 + n <= output.ptr() + ref.nbSamples());
            if (op == 2)
            {
                arm_pid_reset_f32(&S);
                bound = 0.0;
            }
            else
            {
                S.Kp = g[0]; S.Ki = g[1]; S.Kd = g[2];
                arm_pid_init_f32(&S, (int32_t)op);
                bound = op == 1 ? 0.0 : bound;
            }
            memcpy(out, S.state, sizeof(S.state));
            ASSERT_TRUE(out[0] == expected[0] && out[1] == expected[1] && near(out[2], expected[2], bound));
            out += 3;
            expected += 3;
            for (uint32_t i = 0; i < n; i++)
            {
                bound += STEP_ERROR * (fabs((double)S.A0 * x[i]) + fabs((double)S.A1 * S.state[0])
                                       + fabs((double)S.A2 * S.state[1]) + fabs((double)S.state[2]));
                *out = arm_pid_f32(&S, x[i]);
                ASSERT_TRUE(near(*out++, *expected++, bound));
            }
        }
        ASSERT_TRUE(out == output.ptr() + ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
    }

    void ControllerPIDF32::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)params;
        gains.reload(ControllerPIDF32::GAINS_F32_ID,mgr);
        inputs.reload(ControllerPIDF32::INPUTS_F32_ID,mgr);
        configs.reload(ControllerPIDF32::CONFIGS_U32_ID,mgr);
        ref.reload(id == ControllerPIDF32::TEST_PID_INIT_F32_1 ? ControllerPIDF32::INITREFS_F32_ID : ControllerPIDF32::REFS_F32_ID,mgr);
        output.create(ref.nbSamples(),ControllerPIDF32::OUT_F32_ID,mgr);
    }

    void ControllerPIDF32::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
