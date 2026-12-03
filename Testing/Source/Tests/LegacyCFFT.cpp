#include "LegacyCFFT.h"

namespace
{

template<typename Instance, typename T, typename Init, typename Execute>
void checkFloat(Client::Pattern<T> &input, Client::Pattern<uint32_t> &sizes,
                Client::RefPattern<T> &reference, Client::LocalPattern<T> &output,
                Init init, Execute execute, uint32_t invalidLength,
                float absError, float relError, float snr)
{
    // At 4096 points, 0.003 absolute, 0.002 relative, and 55 dB cover float32 rounding and twiddle quantization.
    LegacyCFFTTest::run<true, T, Instance>(input, sizes, reference, output, init,
                                           execute, invalidLength, absError, relError, snr);
}

template<typename Instance, typename T, typename Init, typename Execute>
void checkFixed(Client::Pattern<T> &input, Client::Pattern<uint32_t> &sizes,
                Client::RefPattern<T> &reference, Client::LocalPattern<T> &output,
                Init init, Execute execute, uint32_t invalidLength)
{
    LegacyCFFTTest::run<false, T, Instance>(input, sizes, reference, output, init,
                                            execute, invalidLength, 0.0f, 0.0f, 0.0f);
}

}

void LegacyCFFT::test_radix2_f32()
{
    checkFloat<arm_cfft_radix2_instance_f32>(
        inputF32, sizesRadix2, refRadix2F32, outputF32,
        [](arm_cfft_radix2_instance_f32 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_f32(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_f32 *s, float32_t *p) { arm_cfft_radix2_f32(s, p); },
        12, 0.003f, 0.002f, 55.0f);
}

void LegacyCFFT::test_radix4_f32()
{
    checkFloat<arm_cfft_radix4_instance_f32>(
        inputF32, sizesRadix4, refRadix4F32, outputF32,
        [](arm_cfft_radix4_instance_f32 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix4_init_f32(s, n, i, b);
        },
        [](const arm_cfft_radix4_instance_f32 *s, float32_t *p) { arm_cfft_radix4_f32(s, p); },
        32, 0.003f, 0.002f, 55.0f);
}

void LegacyCFFT::test_radix2_q15()
{
    checkFixed<arm_cfft_radix2_instance_q15>(
        inputQ15, sizesRadix2, refRadix2Q15, outputQ15,
        [](arm_cfft_radix2_instance_q15 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_q15(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_q15 *s, q15_t *p) { arm_cfft_radix2_q15(s, p); },
        12);
}

void LegacyCFFT::test_radix4_q15()
{
    checkFixed<arm_cfft_radix4_instance_q15>(
        inputQ15, sizesRadix4, refRadix4Q15, outputQ15,
        [](arm_cfft_radix4_instance_q15 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix4_init_q15(s, n, i, b);
        },
        [](const arm_cfft_radix4_instance_q15 *s, q15_t *p) { arm_cfft_radix4_q15(s, p); },
        32);
}

void LegacyCFFT::test_radix2_q31()
{
    checkFixed<arm_cfft_radix2_instance_q31>(
        inputQ31, sizesRadix2, refRadix2Q31, outputQ31,
        [](arm_cfft_radix2_instance_q31 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_q31(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_q31 *s, q31_t *p) { arm_cfft_radix2_q31(s, p); },
        12);
}

void LegacyCFFT::test_radix4_q31()
{
    checkFixed<arm_cfft_radix4_instance_q31>(
        inputQ31, sizesRadix4, refRadix4Q31, outputQ31,
        [](arm_cfft_radix4_instance_q31 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix4_init_q31(s, n, i, b);
        },
        [](const arm_cfft_radix4_instance_q31 *s, q31_t *p) { arm_cfft_radix4_q31(s, p); },
        32);
}

void LegacyCFFT::setUp(Testing::testID_t id, std::vector<Testing::param_t>& params, Client::PatternMgr *mgr)
{
    (void)params;
    switch (id)
    {
    case LegacyCFFT::TEST_RADIX2_F32_1:
        inputF32.reload(INPUT_F32_ID, mgr);
        sizesRadix2.reload(SIZES_RADIX2_U32_ID, mgr);
        refRadix2F32.reload(REF_RADIX2_F32_ID, mgr);
        outputF32.create(refRadix2F32.nbSamples(), OUT_F32_ID, mgr);
        break;
    case LegacyCFFT::TEST_RADIX4_F32_2:
        inputF32.reload(INPUT_F32_ID, mgr);
        sizesRadix4.reload(SIZES_RADIX4_U32_ID, mgr);
        refRadix4F32.reload(REF_RADIX4_F32_ID, mgr);
        outputF32.create(refRadix4F32.nbSamples(), OUT_F32_ID, mgr);
        break;
    case LegacyCFFT::TEST_RADIX2_Q15_3:
        inputQ15.reload(INPUT_Q15_ID, mgr);
        sizesRadix2.reload(SIZES_RADIX2_U32_ID, mgr);
        refRadix2Q15.reload(REF_RADIX2_Q15_ID, mgr);
        outputQ15.create(refRadix2Q15.nbSamples(), OUT_Q15_ID, mgr);
        break;
    case LegacyCFFT::TEST_RADIX4_Q15_4:
        inputQ15.reload(INPUT_Q15_ID, mgr);
        sizesRadix4.reload(SIZES_RADIX4_U32_ID, mgr);
        refRadix4Q15.reload(REF_RADIX4_Q15_ID, mgr);
        outputQ15.create(refRadix4Q15.nbSamples(), OUT_Q15_ID, mgr);
        break;
    case LegacyCFFT::TEST_RADIX2_Q31_5:
        inputQ31.reload(INPUT_Q31_ID, mgr);
        sizesRadix2.reload(SIZES_RADIX2_U32_ID, mgr);
        refRadix2Q31.reload(REF_RADIX2_Q31_ID, mgr);
        outputQ31.create(refRadix2Q31.nbSamples(), OUT_Q31_ID, mgr);
        break;
    case LegacyCFFT::TEST_RADIX4_Q31_6:
        inputQ31.reload(INPUT_Q31_ID, mgr);
        sizesRadix4.reload(SIZES_RADIX4_U32_ID, mgr);
        refRadix4Q31.reload(REF_RADIX4_Q31_ID, mgr);
        outputQ31.create(refRadix4Q31.nbSamples(), OUT_Q31_ID, mgr);
        break;
    }
}

void LegacyCFFT::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
{
    switch (id)
    {
    case LegacyCFFT::TEST_RADIX2_F32_1:
    case LegacyCFFT::TEST_RADIX4_F32_2:
        outputF32.dump(mgr);
        break;
    case LegacyCFFT::TEST_RADIX2_Q15_3:
    case LegacyCFFT::TEST_RADIX4_Q15_4:
        outputQ15.dump(mgr);
        break;
    case LegacyCFFT::TEST_RADIX2_Q31_5:
    case LegacyCFFT::TEST_RADIX4_Q31_6:
        outputQ31.dump(mgr);
        break;
    }
}
