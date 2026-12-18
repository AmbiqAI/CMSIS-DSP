#include "CmplxMagNaNF32.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "Error.h"

/* Inputs are multiples of 1/4 below 8, so every sum of squares is exact and its square root is
   the correctly rounded one under any flags. A NaN sum gives 0, as arm_sqrt_f32 returns; under
   -ffinite-math-only that result is not defined, so the NaN inputs are left out there. */
#if defined(__FINITE_MATH_ONLY__) && (__FINITE_MATH_ONLY__ != 0)
#define CMPLX_MAG_NAN_INPUTS 0
#else
#define CMPLX_MAG_NAN_INPUTS 1
#endif

/* The Helium and Neon kernels take their block square roots by Newton iteration: neither correctly
   rounded nor 0 for a NaN. This suite checks the scalar path only. */
#if defined(ARM_MATH_NEON) || (defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE))
#define CMPLX_MAG_SCALAR 0
#else
#define CMPLX_MAG_SCALAR 1
#endif

#if CMPLX_MAG_SCALAR
static const uint32_t N = 11U;      /* two blocks of four and a tail of three */
#if CMPLX_MAG_NAN_INPUTS
static const uint32_t NAN_AT[] = {1U, 6U, 9U};
#endif

static uint32_t bits(float32_t x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static void fill(float32_t *src)
{
    for (uint32_t i = 0; i < N; ++i)
    {
        src[2U * i] = 0.25f * (float32_t)(i + 1U);
        src[2U * i + 1U] = -0.5f * (float32_t)(i + 3U);
    }
#if CMPLX_MAG_NAN_INPUTS
    const uint32_t qnan = 0x7FC00000U;
    for (uint32_t k = 0; k < sizeof(NAN_AT) / sizeof(NAN_AT[0]); ++k)
    {
        memcpy(&src[2U * NAN_AT[k] + (k & 1U)], &qnan, sizeof(qnan));
    }
#endif
}

static bool expected(const float32_t *out)
{
    for (uint32_t i = 0; i < N; ++i)
    {
        float32_t re = 0.25f * (float32_t)(i + 1U);
        float32_t im = -0.5f * (float32_t)(i + 3U);
        uint32_t want = bits(sqrtf(re * re + im * im));
#if CMPLX_MAG_NAN_INPUTS
        for (uint32_t k = 0; k < sizeof(NAN_AT) / sizeof(NAN_AT[0]); ++k)
        {
            if (NAN_AT[k] == i)
            {
                want = 0U;
            }
        }
#endif
        if (bits(out[i]) != want)
        {
            printf("arm_cmplx_mag_f32 i=%u got %08x expected %08x\n", (unsigned)i, (unsigned)bits(out[i]),
                   (unsigned)want);
            return false;
        }
    }
    return true;
}
#endif

    void CmplxMagNaNF32::test_cmplx_mag_nan_f32()
    {
#if CMPLX_MAG_SCALAR
        float32_t src[2U * N];
        float32_t dst[N + 1U];
        const uint32_t canary = 0xA5A5A5A5U;

        fill(src);
        memcpy(&dst[N], &canary, sizeof(canary));
        arm_cmplx_mag_f32(src, dst, N);
        ASSERT_TRUE(expected(dst));
        ASSERT_TRUE(bits(dst[N]) == canary);

        fill(src);
        arm_cmplx_mag_f32(src, src, N);
        ASSERT_TRUE(expected(src));
#endif
    }

    void CmplxMagNaNF32::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)params;
        (void)mgr;
    }

    void CmplxMagNaNF32::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)mgr;
    }
