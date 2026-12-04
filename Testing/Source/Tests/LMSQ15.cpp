#include "LMSQ15.h"
#include "LMSExact.h"

void LMSQ15::test_lms_q15()
{
    arm_lms_instance_q15 s;
    lmsCases(inputs, desired, coefs, configs, refs, zero, output,
        [&](unsigned t, q15_t *c, q15_t *st, unsigned shift) {
            arm_lms_init_q15(&s, t, c, st, 512, 9, shift);
        },
        [&](const q15_t *x, q15_t *d, q15_t *y, q15_t *e, unsigned n) {
            arm_lms_q15(&s, x, d, y, e, n);
        });
}

void LMSQ15::test_lms_norm_q15()
{
    arm_lms_norm_instance_q15 s;
    lmsCases(inputs, desired, coefs, configs, normrefs, zero, output,
        [&](unsigned t, q15_t *c, q15_t *st, unsigned shift) {
            arm_lms_norm_init_q15(&s, t, c, st, 512, 9, shift);
        },
        [&](const q15_t *x, q15_t *d, q15_t *y, q15_t *e, unsigned n) {
            arm_lms_norm_q15(&s, x, d, y, e, n);
        });
}

void LMSQ15::setUp(Testing::testID_t, std::vector<Testing::param_t>&, Client::PatternMgr *mgr)
{
    inputs.reload(INPUTS_ID, mgr); desired.reload(DESIRED_ID, mgr); coefs.reload(COEFS_ID, mgr);
    configs.reload(CONFIGS_ID, mgr); refs.reload(REFS_ID, mgr); normrefs.reload(NORMREFS_ID, mgr);
    zero.reload(ZERO_ID, mgr);
    output.create(refs.nbSamples(), OUT_ID, mgr);
}
void LMSQ15::tearDown(Testing::testID_t, Client::PatternMgr *mgr) { output.dump(mgr); }
