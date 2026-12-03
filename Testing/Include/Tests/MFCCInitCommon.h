#ifndef MFCC_INIT_COMMON_H
#define MFCC_INIT_COMMON_H

#include <string.h>
#include <vector>
#include "Error.h"
#include "dsp/transform_functions.h"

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

static bool sameCfftInstance(const arm_cfft_instance_q15 &a, const arm_cfft_instance_q15 &b)
{
#if defined(ARM_MATH_NEON)
    return a.fftLen == b.fftLen && a.pTwiddle == b.pTwiddle &&
           a.last_twiddles == b.last_twiddles && a.factors == b.factors &&
           a.algorithm_flag == b.algorithm_flag;
#else
    bool same = a.fftLen == b.fftLen && a.pTwiddle == b.pTwiddle &&
                a.pBitRevTable == b.pBitRevTable && a.bitRevLength == b.bitRevLength;
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
    same = same && a.rearranged_twiddle_tab_stride1_arr == b.rearranged_twiddle_tab_stride1_arr &&
           a.rearranged_twiddle_tab_stride2_arr == b.rearranged_twiddle_tab_stride2_arr &&
           a.rearranged_twiddle_tab_stride3_arr == b.rearranged_twiddle_tab_stride3_arr &&
           a.rearranged_twiddle_stride1 == b.rearranged_twiddle_stride1 &&
           a.rearranged_twiddle_stride2 == b.rearranged_twiddle_stride2 &&
           a.rearranged_twiddle_stride3 == b.rearranged_twiddle_stride3;
#endif
    return same;
#endif
}

static bool sameCfftInstance(const arm_cfft_instance_q31 &a, const arm_cfft_instance_q31 &b)
{
#if defined(ARM_MATH_NEON)
    return a.fftLen == b.fftLen && a.pTwiddle == b.pTwiddle &&
           a.last_twiddles == b.last_twiddles && a.factors == b.factors &&
           a.algorithm_flag == b.algorithm_flag;
#else
    bool same = a.fftLen == b.fftLen && a.pTwiddle == b.pTwiddle &&
                a.pBitRevTable == b.pBitRevTable && a.bitRevLength == b.bitRevLength;
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
    same = same && a.rearranged_twiddle_tab_stride1_arr == b.rearranged_twiddle_tab_stride1_arr &&
           a.rearranged_twiddle_tab_stride2_arr == b.rearranged_twiddle_tab_stride2_arr &&
           a.rearranged_twiddle_tab_stride3_arr == b.rearranged_twiddle_tab_stride3_arr &&
           a.rearranged_twiddle_stride1 == b.rearranged_twiddle_stride1 &&
           a.rearranged_twiddle_stride2 == b.rearranged_twiddle_stride2 &&
           a.rearranged_twiddle_stride3 == b.rearranged_twiddle_stride3;
#endif
    return same;
#endif
}

static bool sameMfccInstance(const arm_mfcc_instance_q15 &a, const arm_mfcc_instance_q15 &b)
{
    bool same = a.dctCoefs == b.dctCoefs && a.filterCoefs == b.filterCoefs &&
                a.windowCoefs == b.windowCoefs && a.filterPos == b.filterPos &&
                a.filterLengths == b.filterLengths && a.fftLen == b.fftLen &&
                a.nbMelFilters == b.nbMelFilters && a.nbDctOutputs == b.nbDctOutputs;
#if defined(ARM_MFCC_USE_CFFT)
    return same && sameCfftInstance(a.cfft, b.cfft);
#elif defined(ARM_MATH_NEON)
    return same && a.rfft.nfft == b.rfft.nfft && a.rfft.ncfft == b.rfft.ncfft &&
           a.rfft.factors == b.rfft.factors && a.rfft.twiddles == b.rfft.twiddles &&
           a.rfft.super_twiddles == b.rfft.super_twiddles;
#else
    /* Fixed-size initializers use compact RFFT tables and a different stride. */
    same = same && a.rfft.fftLenReal == b.rfft.fftLenReal &&
           a.rfft.ifftFlagR == b.rfft.ifftFlagR &&
           a.rfft.bitReverseFlagR == b.rfft.bitReverseFlagR;
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
    return same && sameCfftInstance(a.rfft.cfftInst, b.rfft.cfftInst);
#else
    return same && a.rfft.pCfft == b.rfft.pCfft;
#endif
#endif
}

static bool sameMfccInstance(const arm_mfcc_instance_q31 &a, const arm_mfcc_instance_q31 &b)
{
    bool same = a.dctCoefs == b.dctCoefs && a.filterCoefs == b.filterCoefs &&
                a.windowCoefs == b.windowCoefs && a.filterPos == b.filterPos &&
                a.filterLengths == b.filterLengths && a.fftLen == b.fftLen &&
                a.nbMelFilters == b.nbMelFilters && a.nbDctOutputs == b.nbDctOutputs;
#if defined(ARM_MFCC_USE_CFFT)
    return same && sameCfftInstance(a.cfft, b.cfft);
#elif defined(ARM_MATH_NEON)
    return same && a.rfft.nfft == b.rfft.nfft && a.rfft.ncfft == b.rfft.ncfft &&
           a.rfft.factors == b.rfft.factors && a.rfft.twiddles == b.rfft.twiddles &&
           a.rfft.super_twiddles == b.rfft.super_twiddles;
#else
    /* Fixed-size initializers use compact RFFT tables and a different stride. */
    same = same && a.rfft.fftLenReal == b.rfft.fftLenReal &&
           a.rfft.ifftFlagR == b.rfft.ifftFlagR &&
           a.rfft.bitReverseFlagR == b.rfft.bitReverseFlagR;
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
    return same && sameCfftInstance(a.rfft.cfftInst, b.rfft.cfftInst);
#else
    return same && a.rfft.pCfft == b.rfft.pCfft;
#endif
#endif
}

template <typename Instance>
static bool sameMfccInstance(const Instance &a, const Instance &b)
{
    return memcmp(&a, &b, sizeof(a)) == 0;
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
