#include "LegacyCFFTF16.h"

namespace
{

template<typename Instance, typename Init, typename Execute>
void check(Client::Pattern<float16_t> &input, Client::Pattern<uint32_t> &sizes,
           Client::Pattern<float16_t> &reference, Client::LocalPattern<float16_t> &output,
           Init init, Execute execute, uint32_t invalidLength)
{
    // Binary16 rounds at every scalar operation and target compilers may differ by one ulp in
    // intermediate twiddles. This absolute/relative envelope is below 3% of full scale.
    LegacyCFFTTest::run<true, float16_t, Instance>(
        input, sizes, reference, output, init, execute, invalidLength,
        0.025f, 0.015f, 35.0f);
}

}

void LegacyCFFTF16::test_radix2_f16()
{
    check<arm_cfft_radix2_instance_f16>(
        inputF16, sizesRadix2, refRadix2F16, outputF16,
        [](arm_cfft_radix2_instance_f16 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_f16(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_f16 *s, float16_t *p) { arm_cfft_radix2_f16(s, p); },
        12);
}

void LegacyCFFTF16::test_radix4_f16()
{
    check<arm_cfft_radix4_instance_f16>(
        inputF16, sizesRadix4, refRadix4F16, outputF16,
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
    switch (id)
    {
    case LegacyCFFTF16::TEST_RADIX2_F16_1:
        inputF16.reload(INPUT_F16_ID, mgr);
        sizesRadix2.reload(SIZES_RADIX2_U32_ID, mgr);
        refRadix2F16.reload(REF_RADIX2_F16_ID, mgr);
        outputF16.create(refRadix2F16.nbSamples(), OUT_F16_ID, mgr);
        break;
    case LegacyCFFTF16::TEST_RADIX4_F16_2:
        inputF16.reload(INPUT_F16_ID, mgr);
        sizesRadix4.reload(SIZES_RADIX4_U32_ID, mgr);
        refRadix4F16.reload(REF_RADIX4_F16_ID, mgr);
        outputF16.create(refRadix4F16.nbSamples(), OUT_F16_ID, mgr);
        break;
    }
}

void LegacyCFFTF16::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
{
    (void)id;
    outputF16.dump(mgr);
}
