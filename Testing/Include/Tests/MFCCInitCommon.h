#ifndef MFCC_INIT_COMMON_H
#define MFCC_INIT_COMMON_H

#include <string.h>
#include <vector>
#include "Error.h"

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

static bool sameMfccInstance(const arm_mfcc_instance_q15 &a, const arm_mfcc_instance_q15 &b)
{
    arm_mfcc_instance_q15 x = a, y = b;
#if !defined(ARM_MATH_NEON)
    /* Fixed-size Q15 FFTs use compact coefficient tables; generic FFTs use shared master tables. */
    x.rfft.pTwiddleAReal = y.rfft.pTwiddleAReal = NULL;
    x.rfft.pTwiddleBReal = y.rfft.pTwiddleBReal = NULL;
    x.rfft.twidCoefRModifier = y.rfft.twidCoefRModifier = 0U;
#endif
    return memcmp(&x, &y, sizeof(x)) == 0;
}

static bool sameMfccInstance(const arm_mfcc_instance_q31 &a, const arm_mfcc_instance_q31 &b)
{
    arm_mfcc_instance_q31 x = a, y = b;
#if !defined(ARM_MATH_NEON)
    /* Fixed-size Q31 FFTs use compact coefficient tables; the generic API uses shared master tables. */
    x.rfft.pTwiddleAReal = y.rfft.pTwiddleAReal = NULL;
    x.rfft.pTwiddleBReal = y.rfft.pTwiddleBReal = NULL;
    x.rfft.twidCoefRModifier = y.rfft.twidCoefRModifier = 0U;
#endif
    return memcmp(&x, &y, sizeof(x)) == 0;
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
