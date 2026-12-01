#include "TransformBufferSizesF16.h"
#include <stdio.h>
#include "Error.h"
#include "TransformBufferGuard.h"

/* The float16 transforms of Transform Buffer Sizes, run with guarded buffers (TransformBufferGuard.h). */

#if defined(ARM_MATH_NEON) || defined(ARM_MATH_NEON_FLOAT16)
#error "TransformBufferSizesF16 has no Neon path: the Neon transforms take separate temporary buffers"
#endif

using namespace TransformBufferGuard;

#define ARCH ARM_MATH_DEFAULT_TARGET_ARCH

#if defined(ARM_MFCC_USE_CFFT)
#define MFCC_USE_CFFT 1U
#else
#define MFCC_USE_CFFT 0U
#endif

namespace {

const uint32_t kCfftLengths[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
const uint32_t kRfftLengths[] = {32, 64, 128, 256, 512, 1024, 2048, 4096};

Arena arenaA;
Arena arenaB;

void cfftGuarded(uint8_t ifft)
{
    for (uint32_t n : kCfftLengths)
    {
        arm_cfft_instance_f16 S;
        ASSERT_TRUE(arm_cfft_init_f16(&S, (uint16_t)n) == ARM_MATH_SUCCESS);
        const int32_t size = ifft ? arm_cifft_output_buffer_size(ARCH, ARM_MATH_F16, n)
                                  : arm_cfft_output_buffer_size(ARCH, ARM_MATH_F16, n);
        checkInPlace<float16_t>(arenaA, size, 2 * n, 0x1234U + n,
                                [&](float16_t *p) { arm_cfft_f16(&S, p, ifft, 1); });
    }
}

constexpr uint32_t kNbMel = 2;
constexpr uint32_t kNbDct = 2;
uint32_t mfccPos[kNbMel];
uint32_t mfccLen[kNbMel];
float16_t mfccWindow[4096], mfccFilter[4096], mfccDct[4];

}

    void TransformBufferSizesF16::test_cfft_output_f16()
    {
        cfftGuarded(0);
    }

    void TransformBufferSizesF16::test_cifft_output_f16()
    {
        cfftGuarded(1);
    }

    void TransformBufferSizesF16::test_rfft_output_f16()
    {
        for (uint32_t n : kRfftLengths)
        {
            arm_rfft_fast_instance_f16 S;
            ASSERT_TRUE(arm_rfft_fast_init_f16(&S, (uint16_t)n) == ARM_MATH_SUCCESS);
            const int32_t size = arm_rfft_output_buffer_size(ARCH, ARM_MATH_F16, n);
            checkOutput<float16_t, float16_t>(arenaA, arenaB, n, size, 0x2345U + n,
                [&](float16_t *in, float16_t *out) { arm_rfft_fast_f16(&S, in, out, 0); });
        }
    }

    void TransformBufferSizesF16::test_rifft_input_f16()
    {
        for (uint32_t n : kRfftLengths)
        {
            arm_rfft_fast_instance_f16 S;
            ASSERT_TRUE(arm_rfft_fast_init_f16(&S, (uint16_t)n) == ARM_MATH_SUCCESS);
            const int32_t size = arm_rifft_input_buffer_size(ARCH, ARM_MATH_F16, n);
            checkInput<float16_t>(arenaA, arenaB, size, n, 0x3456U + n,
                [&](float16_t *in, float16_t *out) { arm_rfft_fast_f16(&S, in, out, 1); });
        }
    }

    void TransformBufferSizesF16::test_mfcc_tmp_f16()
    {
        const float16_t dct[4] = {(float16_t)0.5f, (float16_t)0.25f, (float16_t)-0.25f, (float16_t)0.5f};
        for (uint32_t n : kRfftLengths)
        {
            arm_mfcc_instance_f16 S;
            mfccFilters(mfccPos, mfccLen, n, n / 2);
            mfccCoefs<float16_t>(mfccWindow, mfccFilter, mfccDct, n, (float16_t)0.5f, (float16_t)0.25f, dct);
            ASSERT_TRUE(arm_mfcc_init_f16(&S, n, kNbMel, kNbDct, mfccDct, mfccPos, mfccLen, mfccFilter,
                                          mfccWindow) == ARM_MATH_SUCCESS);
            const int32_t size = arm_mfcc_tmp_buffer_size(ARCH, ARM_MATH_F16, n, 1, MFCC_USE_CFFT);
            checkScratch<float16_t, float16_t, kNbDct>(arenaA, arenaB, n, size, 0x4567U + n,
                [&](float16_t *src, float16_t *dst, float16_t *tmp) { arm_mfcc_f16(&S, src, dst, tmp); });
        }
    }

    void TransformBufferSizesF16::test_mfcc_nyquist_bin_f16()
    {
        /* A window of 16/N, an input of amplitude 0.25 and a mel weight of 0.5 on bin N/2 give 2 there. The
           window is not a constant: the bin must stay below 256, where its square overflows a float16. */
        const float16_t dct = (float16_t)0.5f, weight = (float16_t)0.5f;
        for (uint32_t n : kRfftLengths)
        {
            arm_mfcc_instance_f16 S;
            const uint32_t pos = n / 2, len = 1;
            for (uint32_t i = 0; i < n; i++) mfccWindow[i] = (float16_t)(16.0f / (float32_t)n);
            ASSERT_TRUE(arm_mfcc_init_f16(&S, n, 1, 1, &dct, &pos, &len, &weight, mfccWindow) == ARM_MATH_SUCCESS);
            const int32_t size = arm_mfcc_tmp_buffer_size(ARCH, ARM_MATH_F16, n, 1, MFCC_USE_CFFT);
            checkNyquistBin<float16_t>(arenaA, arenaB, n, size, (float16_t)0.25f, 0.5 * log(2.0 + 1.0e-4),
                2.0e-2,
                [&](float16_t *src, float16_t *dst, float16_t *tmp) { arm_mfcc_f16(&S, src, dst, tmp); });
        }
    }

    void TransformBufferSizesF16::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)params;
        (void)mgr;
    }

    void TransformBufferSizesF16::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)mgr;
    }
