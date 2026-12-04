#include "LegacyCFFT.h"

// The q15 kernels round differently with ARM_MATH_DSP and in plain C; #169 tracks which rounding stays.
#if defined(ARM_MATH_DSP)
#define Q15_REFS(RADIX) QUARTER_IDS(REF_RADIX##RADIX##_Q15_DSP)
#define EXPECTED_Q15_FLAG0_ID EXPECTED_RADIX2_Q15_FLAG0_DSP_ID
#define REF_Q15_FWD_REV_ID REF_RADIX2_Q15_DSP_FWD_REV_ID
#else
#define Q15_REFS(RADIX) QUARTER_IDS(REF_RADIX##RADIX##_Q15)
#define EXPECTED_Q15_FLAG0_ID EXPECTED_RADIX2_Q15_FLAG0_ID
#define REF_Q15_FWD_REV_ID REF_RADIX2_Q15_FWD_REV_ID
#endif
#define QUARTER_IDS(REF) REF##_FWD_NOREV_ID, REF##_FWD_REV_ID, REF##_INV_NOREV_ID, REF##_INV_REV_ID

namespace
{

template<typename Instance, typename T, typename Init, typename Execute>
void checkFloat(Client::Pattern<T> &input, Client::Pattern<uint32_t> &sizes,
                Client::Pattern<T> &reference, Client::LocalPattern<T> &output,
                uint8_t inverse, uint8_t bitReverse, Init init, Execute execute, uint32_t invalidLength,
                float absError, float relError, float snr)
{
    // At 4096 points, 0.003 absolute, 0.002 relative, and 55 dB cover float32 rounding and twiddle quantization.
    LegacyCFFTTest::run<true, T, Instance>(input, sizes, reference, output, inverse, bitReverse, init,
                                           execute, invalidLength, absError, relError, snr);
}

template<typename Instance, typename T, typename Init, typename Execute>
void checkFixed(Client::Pattern<T> &input, Client::Pattern<uint32_t> &sizes,
                Client::Pattern<T> &reference, Client::LocalPattern<T> &output,
                uint8_t inverse, uint8_t bitReverse, Init init, Execute execute, uint32_t invalidLength)
{
    LegacyCFFTTest::run<false, T, Instance>(input, sizes, reference, output, inverse, bitReverse, init,
                                            execute, invalidLength, 0.0f, 0.0f, 0.0f);
}

template<typename T, typename Instance, typename Init, typename Execute>
void checkRadix2FlagDefect(Client::Pattern<T> &input,
                           Client::Pattern<T> &reference,
                           Client::Pattern<T> &expectedFlag0,
                           Client::LocalPattern<T> &output,
                           Init init,
                           Execute execute)
{
    const T *source = input.ptr();
    const T *observed = reference.ptr();
    const T *expected = expectedFlag0.ptr();
    T *results = output.ptr();
    const uint32_t length = 16;
    const uint32_t valueCount = 2 * length;
    const uint32_t guardCount = 8;
    const T guard = static_cast<T>(42);
    ASSERT_TRUE(source != NULL && observed != NULL && expected != NULL);
    ASSERT_TRUE(results != NULL && input.nbSamples() >= valueCount && expectedFlag0.nbSamples() == valueCount);
    ASSERT_TRUE(reference.nbSamples() >= valueCount);

    std::vector<T> buffer(valueCount + guardCount, guard);
    Instance instance;
    ASSERT_TRUE(init(&instance, length, 0, 0) == ARM_MATH_SUCCESS);
    std::memcpy(buffer.data(), source, valueCount * sizeof(T));
    execute(&instance, buffer.data());
    for (unsigned int i = valueCount; i < buffer.size(); ++i)
    {
        ASSERT_TRUE(buffer[i] == guard);
    }
    std::copy_n(buffer.data(), valueCount, results);

    // The deprecated q15/q31 wrappers currently bit-reverse even with the flag disabled.
    ASSERT_TRUE(std::memcmp(results, observed, valueCount * sizeof(T)) == 0);
    ASSERT_TRUE(std::memcmp(results, expected, valueCount * sizeof(T)) != 0);
    ASSERT_EMPTY_TAIL(output);
}

}

void LegacyCFFT::test_radix2_f32()
{
    checkFloat<arm_cfft_radix2_instance_f32>(
        inputF32, sizes, refF32, outputF32, inverse, bitReverse,
        [](arm_cfft_radix2_instance_f32 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_f32(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_f32 *s, float32_t *p) { arm_cfft_radix2_f32(s, p); },
        12, 0.003f, 0.002f, 55.0f);
}

void LegacyCFFT::test_radix4_f32()
{
    checkFloat<arm_cfft_radix4_instance_f32>(
        inputF32, sizes, refF32, outputF32, inverse, bitReverse,
        [](arm_cfft_radix4_instance_f32 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix4_init_f32(s, n, i, b);
        },
        [](const arm_cfft_radix4_instance_f32 *s, float32_t *p) { arm_cfft_radix4_f32(s, p); },
        32, 0.003f, 0.002f, 55.0f);
}

void LegacyCFFT::test_radix2_q15()
{
    checkFixed<arm_cfft_radix2_instance_q15>(
        inputQ15, sizes, refQ15, outputQ15, inverse, bitReverse,
        [](arm_cfft_radix2_instance_q15 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_q15(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_q15 *s, q15_t *p) { arm_cfft_radix2_q15(s, p); },
        12);
}

void LegacyCFFT::test_radix4_q15()
{
    checkFixed<arm_cfft_radix4_instance_q15>(
        inputQ15, sizes, refQ15, outputQ15, inverse, bitReverse,
        [](arm_cfft_radix4_instance_q15 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix4_init_q15(s, n, i, b);
        },
        [](const arm_cfft_radix4_instance_q15 *s, q15_t *p) { arm_cfft_radix4_q15(s, p); },
        32);
}

void LegacyCFFT::test_radix2_q31()
{
    checkFixed<arm_cfft_radix2_instance_q31>(
        inputQ31, sizes, refQ31, outputQ31, inverse, bitReverse,
        [](arm_cfft_radix2_instance_q31 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_q31(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_q31 *s, q31_t *p) { arm_cfft_radix2_q31(s, p); },
        12);
}

void LegacyCFFT::test_arm_cfft_radix2_q15_defect_1()
{
    checkRadix2FlagDefect<q15_t, arm_cfft_radix2_instance_q15>(
        inputQ15, refQ15, expectedRadix2Q15Flag0, outputQ15,
        [](arm_cfft_radix2_instance_q15 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_q15(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_q15 *s, q15_t *p) { arm_cfft_radix2_q15(s, p); });
}

void LegacyCFFT::test_arm_cfft_radix2_q31_defect_1()
{
    checkRadix2FlagDefect<q31_t, arm_cfft_radix2_instance_q31>(
        inputQ31, refQ31, expectedRadix2Q31Flag0, outputQ31,
        [](arm_cfft_radix2_instance_q31 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix2_init_q31(s, n, i, b);
        },
        [](const arm_cfft_radix2_instance_q31 *s, q31_t *p) { arm_cfft_radix2_q31(s, p); });
}

void LegacyCFFT::test_radix4_q31()
{
    checkFixed<arm_cfft_radix4_instance_q31>(
        inputQ31, sizes, refQ31, outputQ31, inverse, bitReverse,
        [](arm_cfft_radix4_instance_q31 *s, uint16_t n, uint8_t i, uint8_t b) {
            return arm_cfft_radix4_init_q31(s, n, i, b);
        },
        [](const arm_cfft_radix4_instance_q31 *s, q31_t *p) { arm_cfft_radix4_q31(s, p); },
        32);
}

void LegacyCFFT::setUp(Testing::testID_t id, std::vector<Testing::param_t>& params, Client::PatternMgr *mgr)
{
    (void)params;
    if (id == TEST_ARM_CFFT_RADIX2_Q15_DEFECT_1_25)
    {
        inputQ15.reload(INPUT_Q15_ID, mgr);
        refQ15.reload(REF_Q15_FWD_REV_ID, mgr);
        expectedRadix2Q15Flag0.reload(EXPECTED_Q15_FLAG0_ID, mgr);
        outputQ15.create(32, OUT_Q15_ID, mgr);
        return;
    }
    if (id == TEST_ARM_CFFT_RADIX2_Q31_DEFECT_1_26)
    {
        inputQ31.reload(INPUT_Q31_ID, mgr);
        refQ31.reload(REF_RADIX2_Q31_FWD_REV_ID, mgr);
        expectedRadix2Q31Flag0.reload(EXPECTED_RADIX2_Q31_FLAG0_ID, mgr);
        outputQ31.create(32, OUT_Q31_ID, mgr);
        return;
    }

    // Each function has four tests: forward then inverse, each without and with bit reversal.
    static const int refs[] = {
        QUARTER_IDS(REF_RADIX2_F32), QUARTER_IDS(REF_RADIX4_F32),
        Q15_REFS(2), Q15_REFS(4),
        QUARTER_IDS(REF_RADIX2_Q31), QUARTER_IDS(REF_RADIX4_Q31),
    };
    const unsigned test = id - 1;
    inverse = (test >> 1) & 1;
    bitReverse = test & 1;
    sizes.reload((test & 4) == 0 ? SIZES_RADIX2_U32_ID : SIZES_RADIX4_U32_ID, mgr);
    switch (test / 8)
    {
    case 0:
        inputF32.reload(INPUT_F32_ID, mgr);
        refF32.reload(refs[test], mgr);
        outputF32.create(refF32.nbSamples(), OUT_F32_ID, mgr);
        break;
    case 1:
        inputQ15.reload(INPUT_Q15_ID, mgr);
        refQ15.reload(refs[test], mgr);
        outputQ15.create(refQ15.nbSamples(), OUT_Q15_ID, mgr);
        break;
    case 2:
        inputQ31.reload(INPUT_Q31_ID, mgr);
        refQ31.reload(refs[test], mgr);
        outputQ31.create(refQ31.nbSamples(), OUT_Q31_ID, mgr);
        break;
    }
}

void LegacyCFFT::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
{
    const unsigned test = id - 1;
    if (test < 8)
    {
        outputF32.dump(mgr);
    }
    else if (test < 16 || id == TEST_ARM_CFFT_RADIX2_Q15_DEFECT_1_25)
    {
        outputQ15.dump(mgr);
    }
    else
    {
        outputQ31.dump(mgr);
    }
}
