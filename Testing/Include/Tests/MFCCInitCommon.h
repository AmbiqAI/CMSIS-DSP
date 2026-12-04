#ifndef MFCC_INIT_COMMON_H
#define MFCC_INIT_COMMON_H

#include <string.h>
#include <vector>
#include "Error.h"
#include "dsp/transform_functions.h"
#include "dsp/transform_functions_f16.h"

template <typename T>
struct MFCCInitTables
{
    uint32_t nbMelFilters;
    uint32_t nbDctOutputs;
    const T *dctCoefs;
    const uint32_t *filterPos;
    const uint32_t *filterLengths;
    const T *filterCoefs;
    const T *windowCoefs;
};

template <typename T>
struct MFCCInitTableSet
{
    const T *dctCoefs;
    const uint32_t *filterPos[3];
    const uint32_t *filterLengths[3];
    const T *filterCoefs[3];
    const T *windowCoefs[3];
};

template <typename T>
static MFCCInitTables<T> makeMfccInitTables(uint32_t fftLen, const MFCCInitTableSet<T> &set)
{
    static T largeWindow[4096];
    unsigned int config = fftLen == 256U ? 2U : (fftLen == 512U ? 1U : 0U);

    if (fftLen <= 128U)
    {
        return {1, 1, set.dctCoefs, set.filterPos[2], set.filterLengths[2], set.filterCoefs[2],
                set.windowCoefs[2]};
    }
    if (fftLen <= 1024U)
    {
        return {20, 13, set.dctCoefs, set.filterPos[config], set.filterLengths[config], set.filterCoefs[config],
                set.windowCoefs[config]};
    }

    for (uint32_t i = 0; i < fftLen; i++)
    {
        largeWindow[i] = set.windowCoefs[0][i % 1024U];
    }
    return {20, 13, set.dctCoefs, set.filterPos[0], set.filterLengths[0], set.filterCoefs[0], largeWindow};
}

template <typename Cfft>
static bool sameNeonCfft(const Cfft &a, const Cfft &b)
{
    return a.fftLen == b.fftLen && a.pTwiddle == b.pTwiddle &&
           a.last_twiddles == b.last_twiddles && a.factors == b.factors &&
           a.algorithm_flag == b.algorithm_flag;
}

template <typename Cfft>
static bool sameScalarCfft(const Cfft &a, const Cfft &b)
{
    return a.fftLen == b.fftLen && a.pTwiddle == b.pTwiddle &&
           a.pBitRevTable == b.pBitRevTable && a.bitRevLength == b.bitRevLength;
}

template <typename Cfft>
static bool sameHeliumCfft(const Cfft &a, const Cfft &b)
{
    return sameScalarCfft(a, b) &&
           a.rearranged_twiddle_tab_stride1_arr == b.rearranged_twiddle_tab_stride1_arr &&
           a.rearranged_twiddle_tab_stride2_arr == b.rearranged_twiddle_tab_stride2_arr &&
           a.rearranged_twiddle_tab_stride3_arr == b.rearranged_twiddle_tab_stride3_arr &&
           a.rearranged_twiddle_stride1 == b.rearranged_twiddle_stride1 &&
           a.rearranged_twiddle_stride2 == b.rearranged_twiddle_stride2 &&
           a.rearranged_twiddle_stride3 == b.rearranged_twiddle_stride3;
}

/* The fields of the FFT instances follow the same conditions as their definitions in dsp/transform_functions*.h. */
template <typename Cfft>
static bool sameFixedCfft(const Cfft &a, const Cfft &b)
{
#if defined(ARM_MATH_NEON)
    return sameNeonCfft(a, b);
#elif defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
    return sameHeliumCfft(a, b);
#else
    return sameScalarCfft(a, b);
#endif
}

static inline bool sameFft(const arm_cfft_instance_q15 &a, const arm_cfft_instance_q15 &b)
{
    return sameFixedCfft(a, b);
}

static inline bool sameFft(const arm_cfft_instance_q31 &a, const arm_cfft_instance_q31 &b)
{
    return sameFixedCfft(a, b);
}

static inline bool sameFft(const arm_cfft_instance_f32 &a, const arm_cfft_instance_f32 &b)
{
#if defined(ARM_MATH_NEON)
    return sameNeonCfft(a, b);
#elif defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
    return sameHeliumCfft(a, b);
#else
    return sameScalarCfft(a, b);
#endif
}

#if !defined(ARM_MATH_NEON)
/* The per-size initializers use compact twiddle tables with their own stride, so the coefficients are compared. */
template <typename T>
static bool sameTwiddles(const T *a, uint32_t strideA, const T *b, uint32_t strideB, uint32_t fftLen)
{
    for (uint32_t k = 0; k <= fftLen / 2U; k++)
    {
        if (a[2U * k * strideA] != b[2U * k * strideB] || a[2U * k * strideA + 1U] != b[2U * k * strideB + 1U])
        {
            return false;
        }
    }
    return true;
}
#endif

template <typename Rfft>
static bool sameFixedRfft(const Rfft &a, const Rfft &b)
{
#if defined(ARM_MATH_NEON)
    return a.nfft == b.nfft && a.ncfft == b.ncfft && a.factors == b.factors &&
           a.twiddles == b.twiddles && a.super_twiddles == b.super_twiddles;
#else
    if (a.fftLenReal != b.fftLenReal || a.ifftFlagR != b.ifftFlagR || a.bitReverseFlagR != b.bitReverseFlagR)
    {
        return false;
    }
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
    const bool sameCfft = sameFft(a.cfftInst, b.cfftInst);
#else
    const bool sameCfft = a.pCfft == b.pCfft;
#endif
    return sameCfft &&
           sameTwiddles(a.pTwiddleAReal, a.twidCoefRModifier, b.pTwiddleAReal, b.twidCoefRModifier, a.fftLenReal) &&
           sameTwiddles(a.pTwiddleBReal, a.twidCoefRModifier, b.pTwiddleBReal, b.twidCoefRModifier, a.fftLenReal);
#endif
}

static inline bool sameFft(const arm_rfft_instance_q15 &a, const arm_rfft_instance_q15 &b)
{
    return sameFixedRfft(a, b);
}

static inline bool sameFft(const arm_rfft_instance_q31 &a, const arm_rfft_instance_q31 &b)
{
    return sameFixedRfft(a, b);
}

template <typename Rfft>
static bool sameNeonFastRfft(const Rfft &a, const Rfft &b)
{
    return a.nfft == b.nfft && a.r_twiddles == b.r_twiddles && a.r_factors == b.r_factors &&
           a.r_twiddles_backward == b.r_twiddles_backward && a.r_twiddles_neon == b.r_twiddles_neon &&
           a.r_twiddles_neon_backward == b.r_twiddles_neon_backward &&
           a.r_factors_neon == b.r_factors_neon && a.r_super_twiddles_neon == b.r_super_twiddles_neon;
}

template <typename Rfft>
static bool sameFastRfft(const Rfft &a, const Rfft &b)
{
    return sameFft(a.Sint, b.Sint) && a.fftLenRFFT == b.fftLenRFFT && a.pTwiddleRFFT == b.pTwiddleRFFT;
}

static inline bool sameFft(const arm_rfft_fast_instance_f32 &a, const arm_rfft_fast_instance_f32 &b)
{
#if defined(ARM_MATH_NEON)
    return sameNeonFastRfft(a, b);
#else
    return sameFastRfft(a, b);
#endif
}

#if defined(ARM_FLOAT16_SUPPORTED)
static inline bool sameFft(const arm_cfft_instance_f16 &a, const arm_cfft_instance_f16 &b)
{
#if defined(ARM_MATH_NEON_FLOAT16)
    return sameNeonCfft(a, b);
#elif defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
    return sameHeliumCfft(a, b);
#else
    return sameScalarCfft(a, b);
#endif
}

static inline bool sameFft(const arm_rfft_fast_instance_f16 &a, const arm_rfft_fast_instance_f16 &b)
{
#if defined(ARM_MATH_NEON_FLOAT16)
    return sameNeonFastRfft(a, b);
#else
    return sameFastRfft(a, b);
#endif
}
#endif

template <typename Instance>
static bool sameMfccInstance(const Instance &a, const Instance &b)
{
    return a.dctCoefs == b.dctCoefs && a.filterCoefs == b.filterCoefs &&
           a.windowCoefs == b.windowCoefs && a.filterPos == b.filterPos &&
           a.filterLengths == b.filterLengths && a.fftLen == b.fftLen &&
           a.nbMelFilters == b.nbMelFilters && a.nbDctOutputs == b.nbDctOutputs &&
#if defined(ARM_MFCC_USE_CFFT)
           sameFft(a.cfft, b.cfft);
#else
           sameFft(a.rfft, b.rfft);
#endif
}

template <typename Instance, typename T, typename Init, typename InitGeneric, typename Process>
static void checkMfccInit(uint32_t fftLen,
                          const T *input,
                          const MFCCInitTables<T> &tables,
                          Init init,
                          InitGeneric initGeneric,
                          Process process)
{
    Instance perSize = {};
    Instance generic = {};
    std::vector<T> inputPerSize(fftLen);
    std::vector<T> inputGeneric(fftLen);
    std::vector<T> outputPerSize(tables.nbDctOutputs);
    std::vector<T> outputGeneric(tables.nbDctOutputs);

    memset(&perSize, 0, sizeof(perSize));
    memset(&generic, 0, sizeof(generic));
    ASSERT_TRUE(init(&perSize, tables) == ARM_MATH_SUCCESS);
    ASSERT_TRUE(initGeneric(&generic, tables, fftLen) == ARM_MATH_SUCCESS);
    ASSERT_TRUE(sameMfccInstance(perSize, generic));

    memcpy(inputPerSize.data(), input, fftLen * sizeof(T));
    memcpy(inputGeneric.data(), input, fftLen * sizeof(T));
    process(&perSize, inputPerSize.data(), outputPerSize.data(), fftLen);
    process(&generic, inputGeneric.data(), outputGeneric.data(), fftLen);
    ASSERT_TRUE(memcmp(outputPerSize.data(), outputGeneric.data(),
                       tables.nbDctOutputs * sizeof(T)) == 0);
}

#endif
