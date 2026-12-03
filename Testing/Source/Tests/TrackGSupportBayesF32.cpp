#include "TrackGSupportBayesF32.h"
#include <cstring>
#include "Error.h"

#define CASES 13U
#define MAX_N 17U
#define GUARD 4U
#define CANARY 1234567.0f

void TrackGSupportBayesF32::test_support_remainders_f32()
{
    const float32_t *x = inputs.ptr();
    const float32_t *w = weights.ptr();
    const int16_t *nptr = sizes.ptr();
    const float32_t *copyExpected = copyRef.ptr();
    const float32_t *fillExpected = fillRef.ptr();
    const float64_t *convertExpected = convertRef.ptr();
    const float64_t *averageExpected = averageRef.ptr();
    float32_t *copyResult = copyOutput.ptr();
    float32_t *fillResult = fillOutput.ptr();
    float64_t *convertResult = convertOutput.ptr();
    float32_t *averageResult = averageOutput.ptr();
    unsigned long pos = 0, averagePos = 0;
    const float32_t fillValue = 1.25f;

    ASSERT_TRUE(sizes.nbSamples() == CASES);
    ASSERT_TRUE(inputs.nbSamples() >= MAX_N && weights.nbSamples() >= MAX_N);
    for (unsigned long row = 0; row < CASES; row++)
    {
        const uint32_t n = (uint32_t)nptr[row];
        float32_t copyBuf[MAX_N + GUARD];
        float32_t fillBuf[MAX_N + GUARD];
        float64_t convertBuf[MAX_N + GUARD];

        ASSERT_TRUE(n <= MAX_N);
        ASSERT_TRUE(pos <= copyRef.nbSamples() && n <= copyRef.nbSamples() - pos);
        ASSERT_TRUE(pos <= fillRef.nbSamples() && n <= fillRef.nbSamples() - pos);
        ASSERT_TRUE(pos <= convertRef.nbSamples() && n <= convertRef.nbSamples() - pos);
        for (uint32_t i = 0; i < MAX_N + GUARD; i++)
        {
            copyBuf[i] = fillBuf[i] = CANARY;
            convertBuf[i] = (float64_t)CANARY;
        }

        arm_copy_f32(x, copyBuf, n);
        arm_fill_f32(fillValue, fillBuf, n);
        arm_float_to_f64(x, convertBuf, n);

        ASSERT_TRUE(memcmp(copyBuf, &copyExpected[pos], n * sizeof(float32_t)) == 0);
        ASSERT_TRUE(memcmp(fillBuf, &fillExpected[pos], n * sizeof(float32_t)) == 0);
        ASSERT_TRUE(memcmp(convertBuf, &convertExpected[pos], n * sizeof(float64_t)) == 0);
        for (uint32_t i = n; i < n + GUARD; i++)
        {
            ASSERT_TRUE(copyBuf[i] == CANARY && fillBuf[i] == CANARY);
            ASSERT_TRUE(convertBuf[i] == (float64_t)CANARY);
        }
        memcpy(&copyResult[pos], copyBuf, n * sizeof(float32_t));
        memcpy(&fillResult[pos], fillBuf, n * sizeof(float32_t));
        memcpy(&convertResult[pos], convertBuf, n * sizeof(float64_t));

        const float32_t average = arm_weighted_average_f32(x, w, n);
        // An empty weighted average has no defined numeric result; still exercise its zero-length boundary.
        if (n != 0U)
        {
            double actual = average;
            double expected = averageExpected[averagePos];
            // Float64 references; 2e-6 absolute and 2e-5 relative allow float32 accumulation-order rounding,
            // including the four-lane MVE reduction, without changing the bound between variants.
            ASSERT_CLOSE_ERROR(expected, actual, 2.0e-6, 2.0e-5);
            averageResult[averagePos++] = average;
        }
        pos += n;
    }

    ASSERT_TRUE(pos == copyRef.nbSamples() && averagePos == averageRef.nbSamples());
    ASSERT_EMPTY_TAIL(copyOutput);
    ASSERT_EMPTY_TAIL(fillOutput);
    ASSERT_EMPTY_TAIL(convertOutput);
    ASSERT_EMPTY_TAIL(averageOutput);
    ASSERT_EQ(copyRef, copyOutput);
    ASSERT_EQ(fillRef, fillOutput);
    ASSERT_EQ(convertRef, convertOutput);
}

void TrackGSupportBayesF32::test_gaussian_naive_bayes_remainders_f32()
{
    const float32_t *x = inputs.ptr();
    const int16_t *nptr = sizes.ptr();
    const float32_t *params = bayesParams.ptr();
    const float64_t *expected = bayesRef.ptr();
    const int16_t *predictExpected = predictRef.ptr();
    float32_t *output = bayesOutput.ptr();
    float32_t *temp = bayesTemp.ptr();
    int16_t *predictions = predictOutput.ptr();
    unsigned long refPos = 0;

    ASSERT_TRUE(sizes.nbSamples() == CASES);
    ASSERT_TRUE(inputs.nbSamples() >= MAX_N && bayesParams.nbSamples() == 10U);
    for (unsigned long row = 0; row < CASES - 1U; row++)
    {
        const uint32_t n = (uint32_t)nptr[row];
        float32_t theta[3U * MAX_N];
        float32_t sigma[3U * MAX_N];
        arm_gaussian_naive_bayes_instance_f32 instance;

        ASSERT_TRUE(n <= MAX_N);
        ASSERT_TRUE(refPos <= bayesRef.nbSamples() && 3U <= bayesRef.nbSamples() - refPos);
        for (uint32_t c = 0; c < 3U; c++)
        {
            for (uint32_t i = 0; i < n; i++)
            {
                theta[c * n + i] = params[c];
                sigma[c * n + i] = params[3U + c];
            }
        }
        instance.vectorDimension = n;
        instance.numberOfClasses = 3U;
        instance.theta = theta;
        instance.sigma = sigma;
        instance.classPriors = &params[6];
        instance.epsilon = params[9];

        predictions[row] = (int16_t)arm_gaussian_naive_bayes_predict_f32(
            &instance, x, &output[row * 3U], temp);
        ASSERT_TRUE(predictions[row] == predictExpected[row]);
        for (uint32_t c = 0; c < 3U; c++)
        {
            double actual = output[row * 3U + c];
            double reference = expected[refPos++];
            // Float64 Gaussian log-likelihood references; 1e-4 absolute and 1e-5 relative cover the
            // accumulated float32 log/divide rounding and MVE reciprocal/reduction error at 17 dimensions.
            ASSERT_CLOSE_ERROR(reference, actual, 1.0e-4, 1.0e-5);
        }
    }

    ASSERT_TRUE(refPos + 3U == bayesRef.nbSamples());
    ASSERT_EMPTY_TAIL(bayesOutput);
    ASSERT_EMPTY_TAIL(predictOutput);
    for (unsigned long row = 0; row < CASES - 1U; row++)
    {
        ASSERT_TRUE(predictRef.ptr()[row] == predictOutput.ptr()[row]);
    }
}

void TrackGSupportBayesF32::test_arm_gaussian_naive_bayes_predict_f32_defect_1()
{
    const uint32_t n = MAX_N;
    const float32_t *x = inputs.ptr();
    const float32_t *params = bayesParams.ptr();
    const float64_t *expected = &bayesRef.ptr()[(CASES - 1U) * 3U];
    float32_t theta[3U * MAX_N];
    float32_t sigma[3U * MAX_N];
    float32_t *output = bayesOutput.ptr();
    float32_t *temp = bayesTemp.ptr();
    int16_t *prediction = predictOutput.ptr();
    arm_gaussian_naive_bayes_instance_f32 instance;

    ASSERT_TRUE(inputs.nbSamples() == MAX_N && bayesParams.nbSamples() == 10U);
    for (uint32_t c = 0; c < 3U; c++)
    {
        for (uint32_t i = 0; i < n; i++)
        {
            theta[c * n + i] = params[c];
            sigma[c * n + i] = params[3U + c];
        }
    }
    instance.vectorDimension = n;
    instance.numberOfClasses = 3U;
    instance.theta = theta;
    instance.sigma = sigma;
    instance.classPriors = &params[6];
    instance.epsilon = params[9];

    // On variant G, the one-element MVE tail loads four values from these exact-length buffers.
    prediction[0] = (int16_t)arm_gaussian_naive_bayes_predict_f32(&instance, x, output, temp);
    ASSERT_TRUE(prediction[0] == predictRef.ptr()[CASES - 1U]);
    for (uint32_t c = 0; c < 3U; c++)
    {
        double actual = output[c];
        double reference = expected[c];
        // Float64 references; identical 1e-4 absolute and 1e-5 relative bounds on every variant.
        ASSERT_CLOSE_ERROR(reference, actual, 1.0e-4, 1.0e-5);
    }
    ASSERT_EMPTY_TAIL(bayesOutput);
    ASSERT_EMPTY_TAIL(predictOutput);
}

void TrackGSupportBayesF32::setUp(Testing::testID_t id, std::vector<Testing::param_t> &paramsArgs,
                                  Client::PatternMgr *mgr)
{
    (void)paramsArgs;
    switch (id)
    {
    case TEST_SUPPORT_REMAINDERS_F32_1:
        inputs.reload(TrackGSupportBayesF32::INPUTS_F32_ID, mgr);
        weights.reload(TrackGSupportBayesF32::WEIGHTS_F32_ID, mgr);
        sizes.reload(TrackGSupportBayesF32::SIZES_S16_ID, mgr);
        copyRef.reload(TrackGSupportBayesF32::COPY_REF_F32_ID, mgr);
        fillRef.reload(TrackGSupportBayesF32::FILL_REF_F32_ID, mgr);
        convertRef.reload(TrackGSupportBayesF32::CONVERT_REF_F64_ID, mgr);
        averageRef.reload(TrackGSupportBayesF32::AVERAGE_REF_F64_ID, mgr);
        copyOutput.create(copyRef.nbSamples(), TrackGSupportBayesF32::COPY_OUTPUT_ID, mgr);
        fillOutput.create(fillRef.nbSamples(), TrackGSupportBayesF32::FILL_OUTPUT_ID, mgr);
        convertOutput.create(convertRef.nbSamples(), TrackGSupportBayesF32::CONVERT_OUTPUT_ID, mgr);
        averageOutput.create(averageRef.nbSamples(), TrackGSupportBayesF32::AVERAGE_OUTPUT_ID, mgr);
        break;

    case TEST_GAUSSIAN_NAIVE_BAYES_REMAINDERS_F32_2:
        inputs.reload(TrackGSupportBayesF32::INPUTS_F32_ID, mgr);
        sizes.reload(TrackGSupportBayesF32::SIZES_S16_ID, mgr);
        bayesParams.reload(TrackGSupportBayesF32::BAYES_PARAMS_F32_ID, mgr);
        bayesRef.reload(TrackGSupportBayesF32::BAYES_REF_F64_ID, mgr);
        predictRef.reload(TrackGSupportBayesF32::PREDICT_REF_S16_ID, mgr);
        bayesOutput.create((CASES - 1U) * 3U, TrackGSupportBayesF32::BAYES_OUTPUT_ID, mgr);
        bayesTemp.create(3U, TrackGSupportBayesF32::BAYES_TEMP_ID, mgr);
        predictOutput.create(CASES - 1U, TrackGSupportBayesF32::PREDICT_OUTPUT_ID, mgr);
        break;

    case TEST_ARM_GAUSSIAN_NAIVE_BAYES_PREDICT_F32_DEFECT_1_3:
        inputs.reload(TrackGSupportBayesF32::INPUTS_F32_ID, mgr);
        bayesParams.reload(TrackGSupportBayesF32::BAYES_PARAMS_F32_ID, mgr);
        bayesRef.reload(TrackGSupportBayesF32::BAYES_REF_F64_ID, mgr);
        predictRef.reload(TrackGSupportBayesF32::PREDICT_REF_S16_ID, mgr);
        bayesOutput.create(3U, TrackGSupportBayesF32::BAYES_OUTPUT_ID, mgr);
        bayesTemp.create(3U, TrackGSupportBayesF32::BAYES_TEMP_ID, mgr);
        predictOutput.create(1U, TrackGSupportBayesF32::PREDICT_OUTPUT_ID, mgr);
        break;
    }
}

void TrackGSupportBayesF32::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
{
    switch (id)
    {
    case TEST_SUPPORT_REMAINDERS_F32_1:
        copyOutput.dump(mgr);
        fillOutput.dump(mgr);
        convertOutput.dump(mgr);
        averageOutput.dump(mgr);
        break;

    case TEST_GAUSSIAN_NAIVE_BAYES_REMAINDERS_F32_2:
        bayesOutput.dump(mgr);
        predictOutput.dump(mgr);
        break;

    case TEST_ARM_GAUSSIAN_NAIVE_BAYES_PREDICT_F32_DEFECT_1_3:
        bayesOutput.dump(mgr);
        predictOutput.dump(mgr);
        break;
    }
}
