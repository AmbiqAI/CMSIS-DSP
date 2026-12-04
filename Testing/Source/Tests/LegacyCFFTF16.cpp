#include "LegacyCFFTF16.h"

namespace
{

template<typename Instance, typename Init, typename Execute>
void check(Client::Pattern<float16_t> &input, Client::Pattern<uint32_t> &sizes,
           Client::Pattern<float16_t> &reference, Client::LocalPattern<float16_t> &output,
           uint8_t inverse, uint8_t bitReverse, Init init, Execute execute, uint32_t invalidLength)
{
    // Binary16 rounds at every scalar operation and target compilers may differ by one ulp in
    // intermediate twiddles. This absolute/relative envelope is below 3% of full scale.
    LegacyCFFTTest::run<true, float16_t, Instance>(
        input, sizes, reference, output, inverse, bitReverse, init, execute, invalidLength,
        0.025f, 0.015f, 35.0f);
}

}

void LegacyCFFTF16::test_radix2_f16()
{
    check<arm_cfft_radix2_instance_f16>(
        inputF16, sizes, refF16, outputF16, inverse, bitReverse,
        [](arm_cfft_radix2_instance_f16 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_f16(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_f16 *s, float16_t *p) { arm_cfft_radix2_f16(s, p); },
        12);
}

void LegacyCFFTF16::test_radix4_f16()
{
    check<arm_cfft_radix4_instance_f16>(
        inputF16, sizes, refF16, outputF16, inverse, bitReverse,
        [](arm_cfft_radix4_instance_f16 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix4_init_f16(s, n, i, b);
        },
        [](const arm_cfft_radix4_instance_f16 *s, float16_t *p) { arm_cfft_radix4_f16(s, p); },
        32);
}

void LegacyCFFTF16::setUp(Testing::testID_t id, std::vector<Testing::param_t>& params,
                          Client::PatternMgr *mgr)
{
    (void)params;
    // Each function has four tests: forward then inverse, each without and with bit reversal.
    static const int refs[] = {
        REF_RADIX2_F16_FWD_NOREV_ID, REF_RADIX2_F16_FWD_REV_ID, REF_RADIX2_F16_INV_NOREV_ID, REF_RADIX2_F16_INV_REV_ID,
        REF_RADIX4_F16_FWD_NOREV_ID, REF_RADIX4_F16_FWD_REV_ID, REF_RADIX4_F16_INV_NOREV_ID, REF_RADIX4_F16_INV_REV_ID,
    };
    const unsigned test = id - 1;
    inverse = (test >> 1) & 1;
    bitReverse = test & 1;
    inputF16.reload(INPUT_F16_ID, mgr);
    sizes.reload(test < 4 ? SIZES_RADIX2_U32_ID : SIZES_RADIX4_U32_ID, mgr);
    refF16.reload(refs[test], mgr);
    outputF16.create(refF16.nbSamples(), OUT_F16_ID, mgr);
}

void LegacyCFFTF16::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
{
    (void)id;
    outputF16.dump(mgr);
}
