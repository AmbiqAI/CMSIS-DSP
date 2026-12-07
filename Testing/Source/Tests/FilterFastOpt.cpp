#include "FilterFastOpt.h"
#include <algorithm>
#include <cstring>
#include <vector>
#include "Error.h"

namespace
{
const uint32_t LENGTHS[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33};
const uint32_t FIR_TAPS_Q15[] = {4, 6, 8, 10, 16, 18, 32};
const uint32_t FIR_TAPS_Q31[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33};

template <typename T>
static T canary()
{
    return static_cast<T>(0x5A5A5A5A);
}

template <typename T>
static std::vector<T> zeroResult(uint32_t len)
{
    std::vector<T> result(len + 2U, 0);
    result.front() = canary<T>();
    result.back() = canary<T>();
    return result;
}

template <typename T>
static bool record(Client::LocalPattern<T>& output, unsigned long *pos, const std::vector<T>& buffer, uint32_t len)
{
    if (buffer.size() < len + 2U || buffer.front() != canary<T>() || buffer[len + 1U] != canary<T>() ||
        *pos > output.nbSamples() || len > output.nbSamples() - *pos)
    {
        return false;
    }
    if (len != 0U)
    {
        memcpy(output.ptr() + *pos, buffer.data() + 1U, len * sizeof(T));
    }
    *pos += len;
    return true;
}

static bool scratchGuards(const std::vector<q15_t>& buffer, uint32_t size)
{
    return buffer.size() == size + 2U && buffer.front() == canary<q15_t>() && buffer.back() == canary<q15_t>();
}

static uint32_t scratchSize(uint32_t a, uint32_t b)
{
    const uint32_t small = std::min(a, b);
    return std::max(a, b) + 2U * small - 2U;
}
}

void FilterFastOpt::test_arm_conv_fast_q15()
{
    outputQ15.create(convFastQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = a + b - 1U;
        std::vector<q15_t> result(n + 2U, canary<q15_t>());
        arm_conv_fast_q15(inputsQ15.ptr(), a, inputsQ15.ptr() + 40U, b, result.data() + 1U);
        ASSERT_TRUE(record(outputQ15, &pos, result, n));
    }
    ASSERT_TRUE(pos == convFastQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, convFastQ15Refs);
}

void FilterFastOpt::test_arm_conv_fast_opt_q15()
{
    outputQ15.create(convFastOptQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = a + b - 1U;
        const uint32_t n1 = scratchSize(a, b), n2 = std::min(a, b);
        std::vector<q15_t> result(n + 2U, canary<q15_t>());
        std::vector<q15_t> scratch1(n1 + 2U, canary<q15_t>());
        std::vector<q15_t> scratch2(n2 + 2U, canary<q15_t>());
        arm_conv_fast_opt_q15(inputsQ15.ptr(), a, inputsQ15.ptr() + 40U, b, result.data() + 1U,
                              scratch1.data() + 1U, scratch2.data() + 1U);
        ASSERT_TRUE(record(outputQ15, &pos, result, n));
        ASSERT_TRUE(scratchGuards(scratch1, n1) && scratchGuards(scratch2, n2));
    }
    ASSERT_TRUE(pos == convFastOptQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, convFastOptQ15Refs);
}

void FilterFastOpt::test_arm_conv_opt_q15()
{
    outputQ15.create(convOptQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = a + b - 1U;
        const uint32_t n1 = scratchSize(a, b), n2 = std::min(a, b);
        std::vector<q15_t> result(n + 2U, canary<q15_t>());
        std::vector<q15_t> scratch1(n1 + 2U, canary<q15_t>());
        std::vector<q15_t> scratch2(n2 + 2U, canary<q15_t>());
        arm_conv_opt_q15(inputsQ15.ptr(), a, inputsQ15.ptr() + 40U, b, result.data() + 1U,
                         scratch1.data() + 1U, scratch2.data() + 1U);
        ASSERT_TRUE(record(outputQ15, &pos, result, n));
        ASSERT_TRUE(scratchGuards(scratch1, n1) && scratchGuards(scratch2, n2));
    }
    {
        std::vector<q15_t> result(3U, canary<q15_t>());
        std::vector<q15_t> scratch1(3U, canary<q15_t>());
        std::vector<q15_t> scratch2(3U, canary<q15_t>());
        arm_conv_opt_q15(inputsQ15.ptr() + 213U, 1U, inputsQ15.ptr() + 214U, 1U, result.data() + 1U,
                         scratch1.data() + 1U, scratch2.data() + 1U);
        ASSERT_TRUE(record(outputQ15, &pos, result, 1U));
        ASSERT_TRUE(scratchGuards(scratch1, 1U) && scratchGuards(scratch2, 1U));
    }
    ASSERT_TRUE(pos == convOptQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, convOptQ15Refs);
}

void FilterFastOpt::test_arm_conv_fast_q31()
{
    outputQ31.create(convFastQ31Refs.nbSamples(), OUT_Q31_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = a + b - 1U;
        std::vector<q31_t> result(n + 2U, canary<q31_t>());
        arm_conv_fast_q31(inputsQ31.ptr(), a, inputsQ31.ptr() + 40U, b, result.data() + 1U);
        ASSERT_TRUE(record(outputQ31, &pos, result, n));
    }
    ASSERT_TRUE(pos == convFastQ31Refs.nbSamples());
    ASSERT_EQ(outputQ31, convFastQ31Refs);
}

void FilterFastOpt::test_arm_conv_opt_q7()
{
    outputQ7.create(convOptQ7Refs.nbSamples(), OUT_Q7_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = a + b - 1U;
        const uint32_t n1 = scratchSize(a, b), n2 = std::min(a, b);
        std::vector<q7_t> result(n + 2U, canary<q7_t>());
        std::vector<q15_t> scratch1(n1 + 2U, canary<q15_t>());
        std::vector<q15_t> scratch2(n2 + 2U, canary<q15_t>());
        arm_conv_opt_q7(inputsQ7.ptr(), a, inputsQ7.ptr() + 40U, b, result.data() + 1U,
                        scratch1.data() + 1U, scratch2.data() + 1U);
        ASSERT_TRUE(record(outputQ7, &pos, result, n));
        ASSERT_TRUE(scratchGuards(scratch1, n1) && scratchGuards(scratch2, n2));
    }
    {
        std::vector<q7_t> result(3U, canary<q7_t>());
        std::vector<q15_t> scratch1(3U, canary<q15_t>());
        std::vector<q15_t> scratch2(3U, canary<q15_t>());
        arm_conv_opt_q7(inputsQ7.ptr() + 73U, 1U, inputsQ7.ptr() + 74U, 1U, result.data() + 1U,
                        scratch1.data() + 1U, scratch2.data() + 1U);
        ASSERT_TRUE(record(outputQ7, &pos, result, 1U));
        ASSERT_TRUE(scratchGuards(scratch1, 1U) && scratchGuards(scratch2, 1U));
    }
    ASSERT_TRUE(pos == convOptQ7Refs.nbSamples());
    ASSERT_EQ(outputQ7, convOptQ7Refs);
}

void FilterFastOpt::test_arm_correlate_fast_q15()
{
    outputQ15.create(correlateFastQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = 2U * std::max(a, b) - 1U;
        std::vector<q15_t> result = zeroResult<q15_t>(n);
        arm_correlate_fast_q15(inputsQ15.ptr(), a, inputsQ15.ptr() + 40U, b, result.data() + 1U);
        ASSERT_TRUE(record(outputQ15, &pos, result, n));
    }
    ASSERT_TRUE(pos == correlateFastQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, correlateFastQ15Refs);
}

void FilterFastOpt::test_arm_correlate_fast_opt_q15()
{
    outputQ15.create(correlateFastOptQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = 2U * std::max(a, b) - 1U;
        const uint32_t ns = scratchSize(a, b);
        std::vector<q15_t> result = zeroResult<q15_t>(n);
        std::vector<q15_t> scratch(ns + 2U, canary<q15_t>());
        arm_correlate_fast_opt_q15(inputsQ15.ptr(), a, inputsQ15.ptr() + 40U, b, result.data() + 1U,
                                   scratch.data() + 1U);
        ASSERT_TRUE(record(outputQ15, &pos, result, n));
        ASSERT_TRUE(scratchGuards(scratch, ns));
    }
    ASSERT_TRUE(pos == correlateFastOptQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, correlateFastOptQ15Refs);
}

void FilterFastOpt::test_arm_correlate_opt_q15()
{
    outputQ15.create(correlateOptQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = 2U * std::max(a, b) - 1U;
        const uint32_t ns = scratchSize(a, b);
        std::vector<q15_t> result = zeroResult<q15_t>(n);
        std::vector<q15_t> scratch(ns + 2U, canary<q15_t>());
        arm_correlate_opt_q15(inputsQ15.ptr(), a, inputsQ15.ptr() + 40U, b, result.data() + 1U,
                              scratch.data() + 1U);
        ASSERT_TRUE(record(outputQ15, &pos, result, n));
        ASSERT_TRUE(scratchGuards(scratch, ns));
    }
    {
        std::vector<q15_t> result(3U, canary<q15_t>());
        std::vector<q15_t> scratch(3U, canary<q15_t>());
        arm_correlate_opt_q15(inputsQ15.ptr() + 213U, 1U, inputsQ15.ptr() + 214U, 1U, result.data() + 1U,
                              scratch.data() + 1U);
        ASSERT_TRUE(record(outputQ15, &pos, result, 1U));
        ASSERT_TRUE(scratchGuards(scratch, 1U));
    }
    ASSERT_TRUE(pos == correlateOptQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, correlateOptQ15Refs);
}

void FilterFastOpt::test_arm_correlate_fast_q31()
{
    outputQ31.create(correlateFastQ31Refs.nbSamples(), OUT_Q31_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = 2U * std::max(a, b) - 1U;
        std::vector<q31_t> result = zeroResult<q31_t>(n);
        arm_correlate_fast_q31(inputsQ31.ptr(), a, inputsQ31.ptr() + 40U, b, result.data() + 1U);
        ASSERT_TRUE(record(outputQ31, &pos, result, n));
    }
    ASSERT_TRUE(pos == correlateFastQ31Refs.nbSamples());
    ASSERT_EQ(outputQ31, correlateFastQ31Refs);
}

void FilterFastOpt::test_arm_correlate_opt_q7()
{
    outputQ7.create(correlateOptQ7Refs.nbSamples(), OUT_Q7_ID, manager);
    const uint32_t *cfg = pairs.ptr();
    unsigned long pos = 0;
    for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
    {
        const uint32_t a = cfg[0], b = cfg[1], n = 2U * std::max(a, b) - 1U;
        const uint32_t n1 = scratchSize(a, b), n2 = std::min(a, b);
        std::vector<q7_t> result = zeroResult<q7_t>(n);
        std::vector<q15_t> scratch1(n1 + 2U, canary<q15_t>());
        std::vector<q15_t> scratch2(n2 + 2U, canary<q15_t>());
        arm_correlate_opt_q7(inputsQ7.ptr(), a, inputsQ7.ptr() + 40U, b, result.data() + 1U,
                             scratch1.data() + 1U, scratch2.data() + 1U);
        ASSERT_TRUE(record(outputQ7, &pos, result, n));
        ASSERT_TRUE(scratchGuards(scratch1, n1) && scratchGuards(scratch2, n2));
    }
    {
        std::vector<q7_t> result(3U, canary<q7_t>());
        std::vector<q15_t> scratch1(3U, canary<q15_t>());
        std::vector<q15_t> scratch2(3U, canary<q15_t>());
        arm_correlate_opt_q7(inputsQ7.ptr() + 73U, 1U, inputsQ7.ptr() + 74U, 1U, result.data() + 1U,
                             scratch1.data() + 1U, scratch2.data() + 1U);
        ASSERT_TRUE(record(outputQ7, &pos, result, 1U));
        ASSERT_TRUE(scratchGuards(scratch1, 1U) && scratchGuards(scratch2, 1U));
    }
    ASSERT_TRUE(pos == correlateOptQ7Refs.nbSamples());
    ASSERT_EQ(outputQ7, correlateOptQ7Refs);
}

void FilterFastOpt::test_arm_fir_fast_q15()
{
    outputQ15.create(firFastQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    unsigned long pos = 0;
    for (uint32_t taps : FIR_TAPS_Q15)
    {
        std::vector<q15_t> coefs(40U, 0);
        memcpy(coefs.data(), coefsQ15.ptr(), taps * sizeof(q15_t));
        for (uint32_t n : LENGTHS)
        {
            arm_fir_instance_q15 S;
            const uint32_t initBlock = n == 0U ? 1U : n;
            std::vector<q15_t> state(taps + initBlock + 16U, 0);
            std::vector<q15_t> result(2U * n + 2U, canary<q15_t>());
            ASSERT_TRUE(arm_fir_init_q15(&S, (uint16_t)taps, coefs.data(), state.data(), initBlock) == ARM_MATH_SUCCESS);
            arm_fir_fast_q15(&S, inputsQ15.ptr() + 80U, result.data() + 1U, n);
            arm_fir_fast_q15(&S, inputsQ15.ptr() + 80U + n, result.data() + 1U + n, n);
            ASSERT_TRUE(record(outputQ15, &pos, result, 2U * n));
        }
    }
    {
        arm_fir_instance_q15 S;
        std::vector<q15_t> coefs(40U, 0);
        memcpy(coefs.data(), coefsQ15.ptr() + 33U, 4U * sizeof(q15_t));
        std::vector<q15_t> state(64U, 0), result(10U, canary<q15_t>());
        ASSERT_TRUE(arm_fir_init_q15(&S, 4U, coefs.data(), state.data(), 4U) == ARM_MATH_SUCCESS);
        arm_fir_fast_q15(&S, inputsQ15.ptr() + 205U, result.data() + 1U, 4U);
        arm_fir_fast_q15(&S, inputsQ15.ptr() + 209U, result.data() + 5U, 4U);
        ASSERT_TRUE(record(outputQ15, &pos, result, 8U));
    }
    ASSERT_TRUE(pos == firFastQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, firFastQ15Refs);
}

void FilterFastOpt::test_arm_fir_fast_q31()
{
    outputQ31.create(firFastQ31Refs.nbSamples(), OUT_Q31_ID, manager);
    unsigned long pos = 0;
    for (uint32_t taps : FIR_TAPS_Q31)
    {
        std::vector<q31_t> coefs(36U, 0);
        memcpy(coefs.data(), coefsQ31.ptr(), taps * sizeof(q31_t));
        for (uint32_t n : LENGTHS)
        {
            arm_fir_instance_q31 S;
            const uint32_t initBlock = n == 0U ? 1U : n;
            std::vector<q31_t> state(taps + initBlock + 8U * ((initBlock + 3U) / 4U) + 16U, 0);
            std::vector<q31_t> result(2U * n + 2U, canary<q31_t>());
            arm_fir_init_q31(&S, (uint16_t)taps, coefs.data(), state.data(), initBlock);
            ASSERT_TRUE(S.numTaps == taps && S.pCoeffs == coefs.data() && S.pState == state.data());
            arm_fir_fast_q31(&S, inputsQ31.ptr() + 80U, result.data() + 1U, n);
            arm_fir_fast_q31(&S, inputsQ31.ptr() + 80U + n, result.data() + 1U + n, n);
            ASSERT_TRUE(record(outputQ31, &pos, result, 2U * n));
        }
    }
    {
        arm_fir_instance_q31 S;
        std::vector<q31_t> coefs(36U, 0);
        memcpy(coefs.data(), coefsQ31.ptr() + 33U, 4U * sizeof(q31_t));
        std::vector<q31_t> state(128U, 0), result(10U, canary<q31_t>());
        arm_fir_init_q31(&S, 4U, coefs.data(), state.data(), 4U);
        ASSERT_TRUE(S.numTaps == 4U && S.pCoeffs == coefs.data() && S.pState == state.data());
        arm_fir_fast_q31(&S, inputsQ31.ptr() + 205U, result.data() + 1U, 4U);
        arm_fir_fast_q31(&S, inputsQ31.ptr() + 209U, result.data() + 5U, 4U);
        ASSERT_TRUE(record(outputQ31, &pos, result, 8U));
    }
    ASSERT_TRUE(pos == firFastQ31Refs.nbSamples());
    ASSERT_EQ(outputQ31, firFastQ31Refs);
}

void FilterFastOpt::test_arm_fir_decimate_fast_q15()
{
    outputQ15.create(decimateFastQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    unsigned long pos = 0;
    for (uint32_t taps : FIR_TAPS_Q15)
    {
        std::vector<q15_t> coefs(40U, 0);
        memcpy(coefs.data(), coefsQ15.ptr(), taps * sizeof(q15_t));
        for (uint32_t n : LENGTHS)
        {
            arm_fir_decimate_instance_q15 S;
            const uint32_t block = 2U * n, initBlock = block == 0U ? 2U : block;
            std::vector<q15_t> state(taps + initBlock + 16U, 0);
            std::vector<q15_t> result(2U * n + 2U, canary<q15_t>());
            ASSERT_TRUE(arm_fir_decimate_init_q15(&S, (uint16_t)taps, 2U, coefs.data(), state.data(), initBlock)
                        == ARM_MATH_SUCCESS);
            arm_fir_decimate_fast_q15(&S, inputsQ15.ptr() + 80U, result.data() + 1U, block);
            arm_fir_decimate_fast_q15(&S, inputsQ15.ptr() + 80U + block, result.data() + 1U + n, block);
            ASSERT_TRUE(record(outputQ15, &pos, result, 2U * n));
        }
    }
    {
        arm_fir_decimate_instance_q15 S;
        std::vector<q15_t> coefs(40U, 0);
        memcpy(coefs.data(), coefsQ15.ptr() + 33U, 4U * sizeof(q15_t));
        std::vector<q15_t> state(64U, 0), result(10U, canary<q15_t>());
        ASSERT_TRUE(arm_fir_decimate_init_q15(&S, 4U, 1U, coefs.data(), state.data(), 4U) == ARM_MATH_SUCCESS);
        arm_fir_decimate_fast_q15(&S, inputsQ15.ptr() + 205U, result.data() + 1U, 4U);
        arm_fir_decimate_fast_q15(&S, inputsQ15.ptr() + 209U, result.data() + 5U, 4U);
        ASSERT_TRUE(record(outputQ15, &pos, result, 8U));
    }
    {
        arm_fir_decimate_instance_q15 S;
        q15_t state[16] = {};
        ASSERT_TRUE(arm_fir_decimate_init_q15(&S, 4U, 2U, coefsQ15.ptr(), state, 3U) == ARM_MATH_LENGTH_ERROR);
    }
    ASSERT_TRUE(pos == decimateFastQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, decimateFastQ15Refs);
}

void FilterFastOpt::test_arm_fir_decimate_fast_q31()
{
    outputQ31.create(decimateFastQ31Refs.nbSamples(), OUT_Q31_ID, manager);
    unsigned long pos = 0;
    for (uint32_t taps : FIR_TAPS_Q31)
    {
        std::vector<q31_t> coefs(36U, 0);
        memcpy(coefs.data(), coefsQ31.ptr(), taps * sizeof(q31_t));
        for (uint32_t n : LENGTHS)
        {
            arm_fir_decimate_instance_q31 S;
            const uint32_t block = 2U * n, initBlock = block == 0U ? 2U : block;
            std::vector<q31_t> state(taps + initBlock + 16U, 0);
            std::vector<q31_t> result(2U * n + 2U, canary<q31_t>());
            ASSERT_TRUE(arm_fir_decimate_init_q31(&S, (uint16_t)taps, 2U, coefs.data(), state.data(), initBlock)
                        == ARM_MATH_SUCCESS);
            arm_fir_decimate_fast_q31(&S, inputsQ31.ptr() + 80U, result.data() + 1U, block);
            arm_fir_decimate_fast_q31(&S, inputsQ31.ptr() + 80U + block, result.data() + 1U + n, block);
            ASSERT_TRUE(record(outputQ31, &pos, result, 2U * n));
        }
    }
    {
        arm_fir_decimate_instance_q31 S;
        std::vector<q31_t> coefs(36U, 0);
        memcpy(coefs.data(), coefsQ31.ptr() + 33U, 4U * sizeof(q31_t));
        std::vector<q31_t> state(128U, 0), result(10U, canary<q31_t>());
        ASSERT_TRUE(arm_fir_decimate_init_q31(&S, 4U, 1U, coefs.data(), state.data(), 4U) == ARM_MATH_SUCCESS);
        arm_fir_decimate_fast_q31(&S, inputsQ31.ptr() + 205U, result.data() + 1U, 4U);
        arm_fir_decimate_fast_q31(&S, inputsQ31.ptr() + 209U, result.data() + 5U, 4U);
        ASSERT_TRUE(record(outputQ31, &pos, result, 8U));
    }
    {
        arm_fir_decimate_instance_q31 S;
        q31_t state[16] = {};
        ASSERT_TRUE(arm_fir_decimate_init_q31(&S, 4U, 2U, coefsQ31.ptr(), state, 3U) == ARM_MATH_LENGTH_ERROR);
    }
    ASSERT_TRUE(pos == decimateFastQ31Refs.nbSamples());
    ASSERT_EQ(outputQ31, decimateFastQ31Refs);
}

void FilterFastOpt::test_arm_biquad_cascade_df1_fast_q15()
{
    outputQ15.create(biquadFastQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    unsigned long pos = 0;
    for (uint32_t n : LENGTHS)
    {
        arm_biquad_casd_df1_inst_q15 S;
        q15_t state[4] = {};
        arm_biquad_cascade_df1_init_q15(&S, 1U, biquadCoefsQ15.ptr(), state, 0);
        std::vector<q15_t> result(2U * n + 2U, canary<q15_t>());
        arm_biquad_cascade_df1_fast_q15(&S, inputsQ15.ptr() + 80U, result.data() + 1U, n);
        arm_biquad_cascade_df1_fast_q15(&S, inputsQ15.ptr() + 80U + n, result.data() + 1U + n, n);
        ASSERT_TRUE(record(outputQ15, &pos, result, 2U * n));
        for (q15_t value : state)
        {
            outputQ15.ptr()[pos++] = value;
        }
    }
    ASSERT_TRUE(pos == biquadFastQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, biquadFastQ15Refs);
}

void FilterFastOpt::test_arm_biquad_cascade_df1_fast_q31()
{
    outputQ31.create(biquadFastQ31Refs.nbSamples(), OUT_Q31_ID, manager);
    unsigned long pos = 0;
    for (uint32_t n : LENGTHS)
    {
        arm_biquad_casd_df1_inst_q31 S;
        q31_t state[4] = {};
        arm_biquad_cascade_df1_init_q31(&S, 1U, biquadCoefsQ31.ptr(), state, 0);
        std::vector<q31_t> result(2U * n + 2U, canary<q31_t>());
        arm_biquad_cascade_df1_fast_q31(&S, inputsQ31.ptr() + 80U, result.data() + 1U, n);
        arm_biquad_cascade_df1_fast_q31(&S, inputsQ31.ptr() + 80U + n, result.data() + 1U + n, n);
        ASSERT_TRUE(record(outputQ31, &pos, result, 2U * n));
        for (q31_t value : state)
        {
            outputQ31.ptr()[pos++] = value;
        }
    }
    ASSERT_TRUE(pos == biquadFastQ31Refs.nbSamples());
    ASSERT_EQ(outputQ31, biquadFastQ31Refs);
}

namespace
{
const uint32_t EXACT_SETS[] = {0U, 80U};

static uint32_t partialWindows(uint32_t full, uint32_t *first, uint32_t *points)
{
    const int64_t candidates[] = {0, 1, 2, full / 2U, (int64_t)full - 2, (int64_t)full - 1};
    int64_t chosen[6];
    uint32_t nChosen = 0, count = 0;
    for (int64_t f : candidates)
    {
        if (f < 0 || f >= (int64_t)full || std::find(chosen, chosen + nChosen, f) != chosen + nChosen)
        {
            continue;
        }
        chosen[nChosen++] = f;
    }
    std::sort(chosen, chosen + nChosen);
    for (uint32_t i = 0; i < nChosen; i++)
    {
        const uint32_t f = (uint32_t)chosen[i], rest = full - f;
        first[count] = f;
        points[count++] = 1U;
        if (rest != 1U)
        {
            first[count] = f;
            points[count++] = rest;
        }
    }
    return count;
}
}

void FilterFastOpt::test_arm_conv_q15()
{
    outputQ15.create(convQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    unsigned long pos = 0;
    for (uint32_t base : EXACT_SETS)
    {
        const uint32_t *cfg = pairs.ptr();
        for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
        {
            const uint32_t a = cfg[0], b = cfg[1], n = a + b - 1U;
            std::vector<q15_t> result(n + 2U, canary<q15_t>());
            arm_conv_q15(inputsExactQ15.ptr() + base, a, inputsExactQ15.ptr() + base + 40U, b, result.data() + 1U);
            ASSERT_TRUE(record(outputQ15, &pos, result, n));
        }
    }
    ASSERT_TRUE(pos == convQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, convQ15Refs);
}

void FilterFastOpt::test_arm_correlate_q15()
{
    outputQ15.create(correlateQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    unsigned long pos = 0;
    for (uint32_t base : EXACT_SETS)
    {
        const uint32_t *cfg = pairs.ptr();
        for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
        {
            const uint32_t a = cfg[0], b = cfg[1], n = 2U * std::max(a, b) - 1U;
            std::vector<q15_t> result = zeroResult<q15_t>(n);
            arm_correlate_q15(inputsExactQ15.ptr() + base, a, inputsExactQ15.ptr() + base + 40U, b,
                              result.data() + 1U);
            ASSERT_TRUE(record(outputQ15, &pos, result, n));
        }
    }
    ASSERT_TRUE(pos == correlateQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, correlateQ15Refs);
}

void FilterFastOpt::test_arm_conv_partial_q15()
{
    outputQ15.create(convPartialQ15Refs.nbSamples(), OUT_Q15_ID, manager);
    unsigned long pos = 0;
    for (uint32_t base : EXACT_SETS)
    {
        const uint32_t *cfg = pairs.ptr();
        for (unsigned long i = 0; i < pairs.nbSamples() / 2U; i++, cfg += 2)
        {
            const uint32_t a = cfg[0], b = cfg[1], full = a + b - 1U;
            uint32_t first[12], points[12];
            const uint32_t count = partialWindows(full, first, points);
            for (uint32_t w = 0; w < count; w++)
            {
                std::vector<q15_t> result(full + 2U, canary<q15_t>());
                arm_status status = arm_conv_partial_q15(inputsExactQ15.ptr() + base, a,
                                                         inputsExactQ15.ptr() + base + 40U, b, result.data() + 1U,
                                                         first[w], points[w]);
                ASSERT_TRUE(status == ARM_MATH_SUCCESS);
                for (uint32_t k = 0; k < full + 2U; k++)
                {
                    if (k < first[w] + 1U || k >= first[w] + points[w] + 1U)
                    {
                        ASSERT_TRUE(result[k] == canary<q15_t>());
                    }
                }
                std::vector<q15_t> window(points[w] + 2U, canary<q15_t>());
                std::copy(result.begin() + 1 + first[w], result.begin() + 1 + first[w] + points[w],
                          window.begin() + 1);
                ASSERT_TRUE(record(outputQ15, &pos, window, points[w]));
            }
        }
    }
    ASSERT_TRUE(pos == convPartialQ15Refs.nbSamples());
    ASSERT_EQ(outputQ15, convPartialQ15Refs);
}

void FilterFastOpt::setUp(Testing::testID_t id, std::vector<Testing::param_t>& params, Client::PatternMgr *mgr)
{
    (void)id;
    (void)params;
    manager = mgr;
    inputsQ15.reload(INPUTS_Q15_ID, mgr);
    inputsQ31.reload(INPUTS_Q31_ID, mgr);
    inputsQ7.reload(INPUTS_Q7_ID, mgr);
    coefsQ15.reload(COEFS_Q15_ID, mgr);
    coefsQ31.reload(COEFS_Q31_ID, mgr);
    biquadCoefsQ15.reload(BIQUADCOEFS_Q15_ID, mgr);
    biquadCoefsQ31.reload(BIQUADCOEFS_Q31_ID, mgr);
    pairs.reload(PAIRS_U32_ID, mgr);
    convFastQ15Refs.reload(CONVFASTQ15REFS_Q15_ID, mgr);
    convFastOptQ15Refs.reload(CONVFASTOPTQ15REFS_Q15_ID, mgr);
    convOptQ15Refs.reload(CONVOPTQ15REFS_Q15_ID, mgr);
    convFastQ31Refs.reload(CONVFASTQ31REFS_Q31_ID, mgr);
    convOptQ7Refs.reload(CONVOPTQ7REFS_Q7_ID, mgr);
    correlateFastQ15Refs.reload(CORRELATEFASTQ15REFS_Q15_ID, mgr);
    correlateFastOptQ15Refs.reload(CORRELATEFASTOPTQ15REFS_Q15_ID, mgr);
    correlateOptQ15Refs.reload(CORRELATEOPTQ15REFS_Q15_ID, mgr);
    correlateFastQ31Refs.reload(CORRELATEFASTQ31REFS_Q31_ID, mgr);
    correlateOptQ7Refs.reload(CORRELATEOPTQ7REFS_Q7_ID, mgr);
    firFastQ15Refs.reload(FIRFASTQ15REFS_Q15_ID, mgr);
    firFastQ31Refs.reload(FIRFASTQ31REFS_Q31_ID, mgr);
    decimateFastQ15Refs.reload(DECIMATEFASTQ15REFS_Q15_ID, mgr);
    decimateFastQ31Refs.reload(DECIMATEFASTQ31REFS_Q31_ID, mgr);
    biquadFastQ15Refs.reload(BIQUADFASTQ15REFS_Q15_ID, mgr);
    biquadFastQ31Refs.reload(BIQUADFASTQ31REFS_Q31_ID, mgr);
    inputsExactQ15.reload(INPUTSEXACT_Q15_ID, mgr);
    convQ15Refs.reload(CONVQ15REFS_Q15_ID, mgr);
    correlateQ15Refs.reload(CORRELATEQ15REFS_Q15_ID, mgr);
    convPartialQ15Refs.reload(CONVPARTIALQ15REFS_Q15_ID, mgr);
}

void FilterFastOpt::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
{
    (void)id;
    outputQ15.dump(mgr);
    outputQ31.dump(mgr);
    outputQ7.dump(mgr);
}
