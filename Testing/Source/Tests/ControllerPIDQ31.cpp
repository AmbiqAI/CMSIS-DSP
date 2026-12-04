#include "ControllerPIDQ31.h"
#include <string.h>
#include "Error.h"

/*
 * Ambiq: arm_pid_init_q31, arm_pid_reset_q31 and arm_pid_q31 bit for bit against PatternGeneration/ControllerPID.py
 * (see there). The init test records A0, A1, A2 and the state after each arm_pid_init_q31 call; a configuration
 * row of the sequence test, (op, gain row, input offset, n), calls arm_pid_init_q31 with resetStateFlag op or
 * arm_pid_reset_q31 (op 2), records the state, then the outputs of arm_pid_q31 on n inputs, the state carried.
 */

    void ControllerPIDQ31::test_pid_init_q31()
    {
        const q31_t *g = gains.ptr();
        q31_t *out = output.ptr();

        ASSERT_TRUE(gains.nbSamples() % 3 == 0 && ref.nbSamples() == 4 * gains.nbSamples());
        for (unsigned long r = 0; r < gains.nbSamples() / 3; r++, g += 3)
        {
            for (int32_t flag = 0; flag < 2; flag++, out += 6)
            {
                arm_pid_instance_q31 S;

                memset(&S, 0, sizeof(S));
                S.Kp = g[0]; S.Ki = g[1]; S.Kd = g[2];
                memcpy(S.state, inputs.ptr(), sizeof(S.state));
                arm_pid_init_q31(&S, flag);
                out[0] = S.A0; out[1] = S.A1; out[2] = S.A2;
                memcpy(&out[3], S.state, sizeof(S.state));
            }
        }
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void ControllerPIDQ31::test_pid_q31()
    {
        const uint32_t *cfg = configs.ptr();
        q31_t *out = output.ptr();
        arm_pid_instance_q31 S;

        memset(&S, 0, sizeof(S));
        for (unsigned long r = 0; r < configs.nbSamples() / 4; r++, cfg += 4)
        {
            const uint32_t op = cfg[0], row = cfg[1], n = cfg[3];
            const q31_t *x = inputs.ptr() + cfg[2], *g = gains.ptr() + 3 * row;

            ASSERT_TRUE(op <= 2 && row < gains.nbSamples() / 3 && cfg[2] + n <= inputs.nbSamples());
            ASSERT_TRUE(out + 3 + n <= output.ptr() + ref.nbSamples());
            if (op == 2)
            {
                arm_pid_reset_q31(&S);
            }
            else
            {
                S.Kp = g[0]; S.Ki = g[1]; S.Kd = g[2];
                arm_pid_init_q31(&S, (int32_t)op);
            }
            memcpy(out, S.state, sizeof(S.state));
            out += 3;
            for (uint32_t i = 0; i < n; i++)
            {
                *out++ = arm_pid_q31(&S, x[i]);
            }
        }
        ASSERT_TRUE(out == output.ptr() + ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void ControllerPIDQ31::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)params;
        gains.reload(ControllerPIDQ31::GAINS_Q31_ID,mgr);
        inputs.reload(ControllerPIDQ31::INPUTS_Q31_ID,mgr);
        configs.reload(ControllerPIDQ31::CONFIGS_U32_ID,mgr);
        ref.reload(id == ControllerPIDQ31::TEST_PID_INIT_Q31_1 ? ControllerPIDQ31::INITREFS_Q31_ID : ControllerPIDQ31::REFS_Q31_ID,mgr);
        output.create(ref.nbSamples(),ControllerPIDQ31::OUT_Q31_ID,mgr);
    }

    void ControllerPIDQ31::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
