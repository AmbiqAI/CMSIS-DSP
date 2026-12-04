#include "LMSQ31.h"
#include "LMSExact.h"

void LMSQ31::test_lms_q31()
{
    arm_lms_instance_q31 s;
    lmsCases(inputs, desired, coefs, configs, refs, zero, output,
        [&](unsigned t, q31_t *c, q31_t *st, unsigned shift) {
            arm_lms_init_q31(&s, t, c, st, 33554432, 9, shift);
        },
        [&](const q31_t *x, q31_t *d, q31_t *y, q31_t *e, unsigned n) {
            arm_lms_q31(&s, x, d, y, e, n);
        });
}

void LMSQ31::test_lms_norm_q31()
{
    arm_lms_norm_instance_q31 s;
    lmsCases(inputs, desired, coefs, configs, normrefs, zero, output,
        [&](unsigned t, q31_t *c, q31_t *st, unsigned shift) {
            arm_lms_norm_init_q31(&s, t, c, st, 33554432, 9, shift);
        },
        [&](const q31_t *x, q31_t *d, q31_t *y, q31_t *e, unsigned n) {
            arm_lms_norm_q31(&s, x, d, y, e, n);
        });
}

void LMSQ31::setUp(Testing::testID_t, std::vector<Testing::param_t>&, Client::PatternMgr *mgr)
{
    inputs.reload(INPUTS_ID, mgr); desired.reload(DESIRED_ID, mgr); coefs.reload(COEFS_ID, mgr);
    configs.reload(CONFIGS_ID, mgr); refs.reload(REFS_ID, mgr); normrefs.reload(NORMREFS_ID, mgr);
    zero.reload(ZERO_ID, mgr);
    output.create(refs.nbSamples(), OUT_ID, mgr);
}
void LMSQ31::tearDown(Testing::testID_t, Client::PatternMgr *mgr) { output.dump(mgr); }
