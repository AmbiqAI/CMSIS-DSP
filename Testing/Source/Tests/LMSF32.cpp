#include "LMSF32.h"
#include "LMSExact.h"

void LMSF32::test_lms_f32()
{
    arm_lms_instance_f32 s;
    lmsCases(inputs, desired, coefs, configs, refs, zero, output,
        [&](unsigned t, float32_t *c, float32_t *st, unsigned) {
            arm_lms_init_f32(&s, t, c, st, 1.0f / 64, 9);
        },
        [&](const float32_t *x, float32_t *d, float32_t *y, float32_t *e, unsigned n) {
            arm_lms_f32(&s, x, d, y, e, n);
        });
}

void LMSF32::test_lms_norm_f32()
{
    arm_lms_norm_instance_f32 s;
    lmsCases(inputs, desired, coefs, configs, normrefs, zero, output,
        [&](unsigned t, float32_t *c, float32_t *st, unsigned) {
            arm_lms_norm_init_f32(&s, t, c, st, 1.0f / 64, 9);
        },
        [&](const float32_t *x, float32_t *d, float32_t *y, float32_t *e, unsigned n) {
            arm_lms_norm_f32(&s, x, d, y, e, n);
        });
}

void LMSF32::setUp(Testing::testID_t, std::vector<Testing::param_t>&, Client::PatternMgr *mgr)
{
    inputs.reload(INPUTS_ID, mgr); desired.reload(DESIRED_ID, mgr); coefs.reload(COEFS_ID, mgr);
    configs.reload(CONFIGS_ID, mgr); refs.reload(REFS_ID, mgr); normrefs.reload(NORMREFS_ID, mgr);
    zero.reload(ZERO_ID, mgr);
    output.create(refs.nbSamples(), OUT_ID, mgr);
}
void LMSF32::tearDown(Testing::testID_t, Client::PatternMgr *mgr) { output.dump(mgr); }
