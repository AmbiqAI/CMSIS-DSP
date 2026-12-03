#include "LegacyCFFTF16.h"
#include <algorithm>
#include <cstring>

extern void arm_radix8_butterfly_f16(float16_t *, uint16_t, const float16_t *, uint16_t);

namespace
{

template<typename Instance, typename Init, typename Execute>
void check(Client::Pattern<float16_t> &input, Client::Pattern<uint32_t> &sizes,
           Client::RefPattern<float16_t> &reference, Client::LocalPattern<float16_t> &output,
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

void LegacyCFFTF16::test_radix8_butterfly_f16()
{
    const uint32_t *config = sizesRadix4.ptr();
    const float16_t *source = inputF16.ptr();
    const float16_t *expected = refRadix8F16.ptr();
    float16_t *result = outputF16.ptr();
    arm_cfft_radix4_instance_f16 instance;
    float16_t buffer[2 * 64 + 8];
    const float16_t guard = (float16_t)42.0f;
    ASSERT_TRUE(arm_cfft_radix4_init_f16(&instance, 64, 0, 1) == ARM_MATH_SUCCESS);
    ASSERT_TRUE(config[2] == 64);
    for (unsigned int i = 0; i < 2 * 64 + 8; ++i)
    {
        buffer[i] = guard;
    }
    std::memcpy(buffer, source + config[3], 2 * 64 * sizeof(float16_t));
    arm_radix8_butterfly_f16(buffer, 64, instance.pTwiddle, instance.twidCoefModifier);
    for (unsigned int i = 2 * 64; i < 2 * 64 + 8; ++i)
    {
        ASSERT_TRUE(buffer[i] == guard);
    }
    std::copy_n(buffer, 2 * 64, result);
    ASSERT_CLOSE_ERROR(outputF16, refRadix8F16, 0.025f, 0.015f);
    ASSERT_SNR(outputF16, refRadix8F16, 35.0f);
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
    case LegacyCFFTF16::TEST_RADIX8_BUTTERFLY_F16_3:
        inputF16.reload(INPUT_F16_ID, mgr);
        sizesRadix4.reload(SIZES_RADIX4_U32_ID, mgr);
        refRadix8F16.reload(REF_RADIX8_F16_ID, mgr);
        outputF16.create(refRadix8F16.nbSamples(), OUT_F16_ID, mgr);
        break;
    }
}

void LegacyCFFTF16::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
{
    (void)id;
    outputF16.dump(mgr);
}
