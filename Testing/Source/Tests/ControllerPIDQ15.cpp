#include "ControllerPIDQ15.h"
#include <string.h>
#include "Error.h"

/*
 * Ambiq: arm_pid_init_q15, arm_pid_reset_q15 and arm_pid_q15 bit for bit against PatternGeneration/ControllerPID.py
 * (see there), with ARM_MATH_DSP (targets; A1 and A2 packed in a q31) and without (hosts): the same references.
 * The init test records A0, A1, A2 and the state after each arm_pid_init_q15 call; a configuration row of the
 * sequence test, (op, gain row, input offset, n), calls arm_pid_init_q15 with resetStateFlag op or
 * arm_pid_reset_q15 (op 2), records the state, then the outputs of arm_pid_q15 on n inputs, the state carried.
 * In the last segment A0 = -1 and the input is -0x7FFF, so the sum ends in 0x7FFF: adding one to it changes y.
 */

    void ControllerPIDQ15::test_pid_init_q15()
    {
        const q15_t *g = gains.ptr();
        q15_t *out = output.ptr();

        ASSERT_TRUE(gains.nbSamples() % 3 == 0 && ref.nbSamples() == 4 * gains.nbSamples());
        for (unsigned long r = 0; r < gains.nbSamples() / 3; r++, g += 3)
        {
            for (int32_t flag = 0; flag < 2; flag++, out += 6)
            {
                arm_pid_instance_q15 S;

                memset(&S, 0, sizeof(S));
                S.Kp = g[0]; S.Ki = g[1]; S.Kd = g[2];
                memcpy(S.state, inputs.ptr(), sizeof(S.state));
                arm_pid_init_q15(&S, flag);
#if defined (ARM_MATH_DSP) && defined (ARM_MATH_BIG_ENDIAN)
                out[0] = S.A0; out[1] = (q15_t)(S.A1 >> 16); out[2] = (q15_t)(S.A1 & 0xFFFF);
#elif defined (ARM_MATH_DSP)
                out[0] = S.A0; out[1] = (q15_t)(S.A1 & 0xFFFF); out[2] = (q15_t)(S.A1 >> 16);
#else
                out[0] = S.A0; out[1] = S.A1; out[2] = S.A2;
#endif
                memcpy(&out[3], S.state, sizeof(S.state));
            }
        }
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void ControllerPIDQ15::test_pid_q15()
    {
        const uint32_t *cfg = configs.ptr();
        q15_t *out = output.ptr();
        arm_pid_instance_q15 S;

        memset(&S, 0, sizeof(S));
        for (unsigned long r = 0; r < configs.nbSamples() / 4; r++, cfg += 4)
        {
            const uint32_t op = cfg[0], row = cfg[1], n = cfg[3];
            const q15_t *x = inputs.ptr() + cfg[2], *g = gains.ptr() + 3 * row;

            ASSERT_TRUE(op <= 2 && row < gains.nbSamples() / 3 && cfg[2] + n <= inputs.nbSamples());
            ASSERT_TRUE(out + 3 + n <= output.ptr() + ref.nbSamples());
            if (op == 2)
            {
                arm_pid_reset_q15(&S);
            }
            else
            {
                S.Kp = g[0]; S.Ki = g[1]; S.Kd = g[2];
                arm_pid_init_q15(&S, (int32_t)op);
            }
            memcpy(out, S.state, sizeof(S.state));
            out += 3;
            for (uint32_t i = 0; i < n; i++)
            {
                *out++ = arm_pid_q15(&S, x[i]);
            }
        }
        ASSERT_TRUE(out == output.ptr() + ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void ControllerPIDQ15::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)params;
        gains.reload(ControllerPIDQ15::GAINS_Q15_ID,mgr);
        inputs.reload(ControllerPIDQ15::INPUTS_Q15_ID,mgr);
        configs.reload(ControllerPIDQ15::CONFIGS_U32_ID,mgr);
        ref.reload(id == ControllerPIDQ15::TEST_PID_INIT_Q15_1 ? ControllerPIDQ15::INITREFS_Q15_ID : ControllerPIDQ15::REFS_Q15_ID,mgr);
        output.create(ref.nbSamples(),ControllerPIDQ15::OUT_Q15_ID,mgr);
    }

    void ControllerPIDQ15::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
