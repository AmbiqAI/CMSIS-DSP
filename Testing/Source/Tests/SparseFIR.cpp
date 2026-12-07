#include "SparseFIR.h"
#include "Error.h"

#include <string.h>

#define GUARD 4U
#define MAX_DELAY 30U
#define MAX_BLOCK_SIZE 33U
#define GUARD_VALUE 4096
#define Q7_CANARY ((q7_t)101)

static float32_t stateF32[GUARD + MAX_DELAY + MAX_BLOCK_SIZE + GUARD];
static float32_t scratchF32[GUARD + MAX_BLOCK_SIZE + GUARD];
static float32_t srcF32[GUARD + MAX_BLOCK_SIZE + GUARD];
static float32_t dstF32[GUARD + MAX_BLOCK_SIZE + GUARD];
static q31_t stateQ31[GUARD + MAX_DELAY + MAX_BLOCK_SIZE + GUARD];
static q31_t scratchQ31[GUARD + MAX_BLOCK_SIZE + GUARD];
static q31_t srcQ31[GUARD + MAX_BLOCK_SIZE + GUARD];
static q31_t dstQ31[GUARD + MAX_BLOCK_SIZE + GUARD];
static q15_t stateQ15[GUARD + MAX_DELAY + MAX_BLOCK_SIZE + GUARD];
static q15_t scratchQ15[GUARD + MAX_BLOCK_SIZE + GUARD];
static q15_t srcQ15[GUARD + MAX_BLOCK_SIZE + GUARD];
static q15_t dstQ15[GUARD + MAX_BLOCK_SIZE + GUARD];
static q31_t scratchOutQ15[GUARD + MAX_BLOCK_SIZE + GUARD];
static q7_t stateQ7[GUARD + MAX_DELAY + MAX_BLOCK_SIZE + GUARD];
static q7_t scratchQ7[GUARD + MAX_BLOCK_SIZE + GUARD];
static q7_t srcQ7[GUARD + MAX_BLOCK_SIZE + GUARD];
static q7_t dstQ7[GUARD + MAX_BLOCK_SIZE + GUARD];
static q31_t scratchOutQ7[GUARD + MAX_BLOCK_SIZE + GUARD];

template <typename T, size_t N>
static void fill(T (&buffer)[N], T value)
{
    for (size_t i = 0; i < N; i++)
    {
        buffer[i] = value;
    }
}

template <typename T, size_t N>
static void checkBuffer(T (&buffer)[N], uint32_t start, uint32_t length, T canary)
{
    for (size_t i = 0; i < N; i++)
    {
        ASSERT_TRUE((i >= start && i < start + length) || buffer[i] == canary);
    }
}

static void checkState(const float32_t *state, uint32_t length)
{
    for (uint32_t i = 0; i < length; i++)
    {
        ASSERT_TRUE(state[i] == 0.0f);
    }
}

static void checkState(const q31_t *state, uint32_t length)
{
    for (uint32_t i = 0; i < length; i++)
    {
        ASSERT_TRUE(state[i] == 0);
    }
}

static void checkState(const q15_t *state, uint32_t length)
{
    for (uint32_t i = 0; i < length; i++)
    {
        ASSERT_TRUE(state[i] == 0);
    }
}

static void checkState(const q7_t *state, uint32_t length)
{
    for (uint32_t i = 0; i < length; i++)
    {
        ASSERT_TRUE(state[i] == 0);
    }
}

static q31_t scratchOutUnused[GUARD + MAX_BLOCK_SIZE + GUARD];

/* A one-tap filter (the first coefficient at the third delay), whose outputs go to output, then a filter with no
   tap, which must leave every buffer and stateIndex as they are; three calls each per block size. */
template <typename T, size_t NS, size_t NB, typename Init, typename Run, typename Index>
static void checkShortFilters(const uint32_t *config, unsigned long rows, const T *inputs, unsigned long nbInputs,
                              T *output, unsigned long &outputPos, T canary, T (&state)[NS], T (&src)[NB],
                              T (&dst)[NB], T (&scratch)[NB], q31_t (&scratchOut)[NB], Init init, Run run,
                              Index stateIndex)
{
    for (unsigned long row = 0; row < rows; row++, config += 2)
    {
        const uint32_t blockSize = config[0];
        const uint32_t inputOffset = config[1];
        const uint32_t stateSize = MAX_DELAY + blockSize;

        ASSERT_TRUE(blockSize >= 1U && blockSize <= MAX_BLOCK_SIZE);
        ASSERT_TRUE(inputOffset <= nbInputs && 3U * blockSize <= nbInputs - inputOffset);
        for (const uint16_t numTaps : {(uint16_t)1U, (uint16_t)0U})
        {
            fill(state, canary);
            init(numTaps, &state[GUARD], blockSize);
            checkState(&state[GUARD], stateSize);
            checkBuffer(state, GUARD, stateSize, canary);
            for (uint32_t call = 0; call < 3U; call++)
            {
                fill(src, canary);
                fill(dst, canary);
                fill(scratch, canary);
                fill(scratchOut, (q31_t)GUARD_VALUE);
                memcpy(&src[GUARD], &inputs[inputOffset + call * blockSize], blockSize * sizeof(T));
                run(&src[GUARD], &dst[GUARD], &scratch[GUARD], &scratchOut[GUARD], blockSize);
                checkBuffer(src, GUARD, blockSize, canary);
                checkBuffer(state, GUARD, stateSize, canary);
                if (numTaps == 0U)
                {
                    checkBuffer(dst, 0U, 0U, canary);
                    checkBuffer(scratch, 0U, 0U, canary);
                    checkBuffer(scratchOut, 0U, 0U, (q31_t)GUARD_VALUE);
                    checkState(&state[GUARD], stateSize);
                    ASSERT_TRUE(stateIndex() == 0U);
                }
                else
                {
                    memcpy(&output[outputPos], &dst[GUARD], blockSize * sizeof(T));
                    outputPos += blockSize;
                    checkBuffer(dst, GUARD, blockSize, canary);
                    checkBuffer(scratch, GUARD, blockSize, canary);
                    checkBuffer(scratchOut, GUARD, blockSize, (q31_t)GUARD_VALUE);
                }
            }
        }
    }
}

    void SparseFIR::test_sparse_f32()
    {
        const uint32_t *config = configs.ptr();
        const float32_t *inputs = inputsF32.ptr();
        const float32_t *coefs = coefsF32.ptr();
        int32_t *tapDelays = delays.ptr();
        float32_t *output = outputF32.ptr();
        unsigned long outputPos = 0;

        ASSERT_TRUE(configs.nbSamples() % 2U == 0U);
        for (unsigned long row = 0; row < configs.nbSamples() / 2U; row++, config += 2)
        {
            const uint32_t blockSize = config[0];
            const uint32_t inputOffset = config[1];
            const uint32_t stateSize = MAX_DELAY + blockSize;
            arm_fir_sparse_instance_f32 instance;

            ASSERT_TRUE(blockSize >= 1U && blockSize <= MAX_BLOCK_SIZE);
            ASSERT_TRUE(inputOffset <= inputsF32.nbSamples() &&
                        3U * blockSize <= inputsF32.nbSamples() - inputOffset);
            fill(stateF32, (float32_t)GUARD_VALUE);
            arm_fir_sparse_init_f32(&instance, 4U, coefs, &stateF32[GUARD],
                                    tapDelays, MAX_DELAY, blockSize);
            checkState(&stateF32[GUARD], stateSize);
            checkBuffer(stateF32, GUARD, stateSize, (float32_t)GUARD_VALUE);

            fill(dstF32, (float32_t)GUARD_VALUE);
            fill(scratchF32, (float32_t)GUARD_VALUE);
            arm_fir_sparse_f32(&instance, &inputs[inputOffset], &dstF32[GUARD],
                               &scratchF32[GUARD], 0U);
            ASSERT_TRUE(dstF32[GUARD] == (float32_t)GUARD_VALUE);
            ASSERT_TRUE(scratchF32[GUARD] == (float32_t)GUARD_VALUE);

            for (uint32_t call = 0; call < 3U; call++)
            {
                fill(srcF32, (float32_t)GUARD_VALUE);
                fill(dstF32, (float32_t)GUARD_VALUE);
                fill(scratchF32, (float32_t)GUARD_VALUE);
                memcpy(&srcF32[GUARD], &inputs[inputOffset + call * blockSize],
                       blockSize * sizeof(float32_t));
                arm_fir_sparse_f32(&instance, &srcF32[GUARD], &dstF32[GUARD],
                                   &scratchF32[GUARD], blockSize);
                memcpy(&output[outputPos], &dstF32[GUARD], blockSize * sizeof(float32_t));
                outputPos += blockSize;
                checkBuffer(srcF32, GUARD, blockSize, (float32_t)GUARD_VALUE);
                checkBuffer(dstF32, GUARD, blockSize, (float32_t)GUARD_VALUE);
                checkBuffer(scratchF32, GUARD, blockSize, (float32_t)GUARD_VALUE);
                checkBuffer(stateF32, GUARD, stateSize, (float32_t)GUARD_VALUE);
            }
        }

        ASSERT_TRUE(outputPos == refF32.nbSamples());
        ASSERT_EMPTY_TAIL(outputF32);
        // |x| <= 20/128 and sum(|c|) < 0.915, so gamma_7 * sum(|x*c|) < 6e-8; 1e-7 covers all variants.
        ASSERT_NEAR_EQ(outputF32, refF32, 1.0e-7f);
    }

    void SparseFIR::test_sparse_q31()
    {
        const uint32_t *config = configs.ptr();
        const q31_t *inputs = inputsQ31.ptr();
        const q31_t *coefs = coefsQ31.ptr();
        int32_t *tapDelays = delays.ptr();
        q31_t *output = outputQ31.ptr();
        unsigned long outputPos = 0;

        ASSERT_TRUE(configs.nbSamples() % 2U == 0U);
        for (unsigned long row = 0; row < configs.nbSamples() / 2U; row++, config += 2)
        {
            const uint32_t blockSize = config[0];
            const uint32_t inputOffset = config[1];
            const uint32_t stateSize = MAX_DELAY + blockSize;
            arm_fir_sparse_instance_q31 instance;

            ASSERT_TRUE(blockSize >= 1U && blockSize <= MAX_BLOCK_SIZE);
            ASSERT_TRUE(inputOffset <= inputsQ31.nbSamples() &&
                        3U * blockSize <= inputsQ31.nbSamples() - inputOffset);
            fill(stateQ31, (q31_t)GUARD_VALUE);
            arm_fir_sparse_init_q31(&instance, 4U, coefs, &stateQ31[GUARD],
                                    tapDelays, MAX_DELAY, blockSize);
            checkState(&stateQ31[GUARD], stateSize);
            checkBuffer(stateQ31, GUARD, stateSize, (q31_t)GUARD_VALUE);

            fill(dstQ31, (q31_t)GUARD_VALUE);
            fill(scratchQ31, (q31_t)GUARD_VALUE);
            arm_fir_sparse_q31(&instance, &inputs[inputOffset], &dstQ31[GUARD],
                               &scratchQ31[GUARD], 0U);
            ASSERT_TRUE(dstQ31[GUARD] == (q31_t)GUARD_VALUE);
            ASSERT_TRUE(scratchQ31[GUARD] == (q31_t)GUARD_VALUE);

            for (uint32_t call = 0; call < 3U; call++)
            {
                fill(srcQ31, (q31_t)GUARD_VALUE);
                fill(dstQ31, (q31_t)GUARD_VALUE);
                fill(scratchQ31, (q31_t)GUARD_VALUE);
                memcpy(&srcQ31[GUARD], &inputs[inputOffset + call * blockSize],
                       blockSize * sizeof(q31_t));
                arm_fir_sparse_q31(&instance, &srcQ31[GUARD], &dstQ31[GUARD],
                                   &scratchQ31[GUARD], blockSize);
                memcpy(&output[outputPos], &dstQ31[GUARD], blockSize * sizeof(q31_t));
                outputPos += blockSize;
                checkBuffer(srcQ31, GUARD, blockSize, (q31_t)GUARD_VALUE);
                checkBuffer(dstQ31, GUARD, blockSize, (q31_t)GUARD_VALUE);
                checkBuffer(scratchQ31, GUARD, blockSize, (q31_t)GUARD_VALUE);
                checkBuffer(stateQ31, GUARD, stateSize, (q31_t)GUARD_VALUE);
            }
        }

        ASSERT_TRUE(outputPos == refQ31.nbSamples());
        ASSERT_EMPTY_TAIL(outputQ31);
        ASSERT_EQ(outputQ31, refQ31);
    }

    void SparseFIR::test_sparse_q15()
    {
        const uint32_t *config = configs.ptr();
        const q15_t *inputs = inputsQ15.ptr();
        const q15_t *coefs = coefsQ15.ptr();
        int32_t *tapDelays = delays.ptr();
        q15_t *output = outputQ15.ptr();
        unsigned long outputPos = 0;

        ASSERT_TRUE(configs.nbSamples() % 2U == 0U);
        for (unsigned long row = 0; row < configs.nbSamples() / 2U; row++, config += 2)
        {
            const uint32_t blockSize = config[0];
            const uint32_t inputOffset = config[1];
            const uint32_t stateSize = MAX_DELAY + blockSize;
            arm_fir_sparse_instance_q15 instance;

            ASSERT_TRUE(blockSize >= 1U && blockSize <= MAX_BLOCK_SIZE);
            ASSERT_TRUE(inputOffset <= inputsQ15.nbSamples() &&
                        3U * blockSize <= inputsQ15.nbSamples() - inputOffset);
            fill(stateQ15, (q15_t)GUARD_VALUE);
            arm_fir_sparse_init_q15(&instance, 4U, coefs, &stateQ15[GUARD],
                                    tapDelays, MAX_DELAY, blockSize);
            checkState(&stateQ15[GUARD], stateSize);
            checkBuffer(stateQ15, GUARD, stateSize, (q15_t)GUARD_VALUE);

            fill(dstQ15, (q15_t)GUARD_VALUE);
            fill(scratchQ15, (q15_t)GUARD_VALUE);
            fill(scratchOutQ15, (q31_t)GUARD_VALUE);
            arm_fir_sparse_q15(&instance, &inputs[inputOffset], &dstQ15[GUARD],
                               &scratchQ15[GUARD], &scratchOutQ15[GUARD], 0U);
            ASSERT_TRUE(dstQ15[GUARD] == (q15_t)GUARD_VALUE);
            ASSERT_TRUE(scratchQ15[GUARD] == (q15_t)GUARD_VALUE);
            ASSERT_TRUE(scratchOutQ15[GUARD] == (q31_t)GUARD_VALUE);

            for (uint32_t call = 0; call < 3U; call++)
            {
                fill(srcQ15, (q15_t)GUARD_VALUE);
                fill(dstQ15, (q15_t)GUARD_VALUE);
                fill(scratchQ15, (q15_t)GUARD_VALUE);
                fill(scratchOutQ15, (q31_t)GUARD_VALUE);
                memcpy(&srcQ15[GUARD], &inputs[inputOffset + call * blockSize],
                       blockSize * sizeof(q15_t));
                arm_fir_sparse_q15(&instance, &srcQ15[GUARD], &dstQ15[GUARD],
                                   &scratchQ15[GUARD], &scratchOutQ15[GUARD], blockSize);
                memcpy(&output[outputPos], &dstQ15[GUARD], blockSize * sizeof(q15_t));
                outputPos += blockSize;
                checkBuffer(srcQ15, GUARD, blockSize, (q15_t)GUARD_VALUE);
                checkBuffer(dstQ15, GUARD, blockSize, (q15_t)GUARD_VALUE);
                checkBuffer(scratchQ15, GUARD, blockSize, (q15_t)GUARD_VALUE);
                checkBuffer(scratchOutQ15, GUARD, blockSize, (q31_t)GUARD_VALUE);
                checkBuffer(stateQ15, GUARD, stateSize, (q15_t)GUARD_VALUE);
            }
        }

        ASSERT_TRUE(outputPos == refQ15.nbSamples());
        ASSERT_EMPTY_TAIL(outputQ15);
        ASSERT_EQ(outputQ15, refQ15);
    }

    void SparseFIR::test_sparse_q7()
    {
        const uint32_t *config = configs.ptr();
        const q7_t *inputs = inputsQ7.ptr();
        const q7_t *coefs = coefsQ7.ptr();
        int32_t *tapDelays = delays.ptr();
        q7_t *output = outputQ7.ptr();
        unsigned long outputPos = 0;

        ASSERT_TRUE(configs.nbSamples() % 2U == 0U);
        for (unsigned long row = 0; row < configs.nbSamples() / 2U; row++, config += 2)
        {
            const uint32_t blockSize = config[0];
            const uint32_t inputOffset = config[1];
            const uint32_t stateSize = MAX_DELAY + blockSize;
            arm_fir_sparse_instance_q7 instance;

            ASSERT_TRUE(blockSize >= 1U && blockSize <= MAX_BLOCK_SIZE);
            ASSERT_TRUE(inputOffset <= inputsQ7.nbSamples() &&
                        3U * blockSize <= inputsQ7.nbSamples() - inputOffset);
            fill(stateQ7, Q7_CANARY);
            arm_fir_sparse_init_q7(&instance, 4U, coefs, &stateQ7[GUARD],
                                   tapDelays, MAX_DELAY, blockSize);
            checkState(&stateQ7[GUARD], stateSize);
            checkBuffer(stateQ7, GUARD, stateSize, Q7_CANARY);

            fill(dstQ7, Q7_CANARY);
            fill(scratchQ7, Q7_CANARY);
            fill(scratchOutQ7, (q31_t)GUARD_VALUE);
            arm_fir_sparse_q7(&instance, &inputs[inputOffset], &dstQ7[GUARD],
                              &scratchQ7[GUARD], &scratchOutQ7[GUARD], 0U);
            ASSERT_TRUE(dstQ7[GUARD] == Q7_CANARY);
            ASSERT_TRUE(scratchQ7[GUARD] == Q7_CANARY);
            ASSERT_TRUE(scratchOutQ7[GUARD] == (q31_t)GUARD_VALUE);

            for (uint32_t call = 0; call < 3U; call++)
            {
                fill(srcQ7, Q7_CANARY);
                fill(dstQ7, Q7_CANARY);
                fill(scratchQ7, Q7_CANARY);
                fill(scratchOutQ7, (q31_t)GUARD_VALUE);
                memcpy(&srcQ7[GUARD], &inputs[inputOffset + call * blockSize],
                       blockSize * sizeof(q7_t));
                arm_fir_sparse_q7(&instance, &srcQ7[GUARD], &dstQ7[GUARD],
                                  &scratchQ7[GUARD], &scratchOutQ7[GUARD], blockSize);
                memcpy(&output[outputPos], &dstQ7[GUARD], blockSize * sizeof(q7_t));
                outputPos += blockSize;
                checkBuffer(srcQ7, GUARD, blockSize, Q7_CANARY);
                checkBuffer(dstQ7, GUARD, blockSize, Q7_CANARY);
                checkBuffer(scratchQ7, GUARD, blockSize, Q7_CANARY);
                checkBuffer(scratchOutQ7, GUARD, blockSize, (q31_t)GUARD_VALUE);
                checkBuffer(stateQ7, GUARD, stateSize, Q7_CANARY);
            }
        }

        ASSERT_TRUE(outputPos == refQ7.nbSamples());
        ASSERT_EMPTY_TAIL(outputQ7);
        ASSERT_EQ(outputQ7, refQ7);
    }

    void SparseFIR::test_sparse_short_f32()
    {
        const float32_t *coefs = coefsF32.ptr();
        int32_t *tapDelays = delays.ptr();
        unsigned long outputPos = 0;
        arm_fir_sparse_instance_f32 instance;

        ASSERT_TRUE(configs.nbSamples() % 2U == 0U && delays.nbSamples() >= 3U);
        checkShortFilters(configs.ptr(), configs.nbSamples() / 2U, inputsF32.ptr(), inputsF32.nbSamples(),
                          outputF32.ptr(), outputPos, (float32_t)GUARD_VALUE, stateF32, srcF32, dstF32, scratchF32,
                          scratchOutUnused,
                          [&](uint16_t numTaps, float32_t *state, uint32_t blockSize) {
                              arm_fir_sparse_init_f32(&instance, numTaps, coefs, state, &tapDelays[2], MAX_DELAY,
                                                     blockSize);
                          },
                          [&](const float32_t *in, float32_t *out, float32_t *scratch, q31_t *scratchOut, uint32_t n) {
                    (void)scratchOut;
                              arm_fir_sparse_f32(&instance, in, out, scratch, n);
                          },
                          [&]() { return instance.stateIndex; });

        ASSERT_TRUE(outputPos == oneTapRefF32.nbSamples());
        ASSERT_EMPTY_TAIL(outputF32);
        ASSERT_EQ(outputF32, oneTapRefF32);
    }

    void SparseFIR::test_sparse_short_q31()
    {
        const q31_t *coefs = coefsQ31.ptr();
        int32_t *tapDelays = delays.ptr();
        unsigned long outputPos = 0;
        arm_fir_sparse_instance_q31 instance;

        ASSERT_TRUE(configs.nbSamples() % 2U == 0U && delays.nbSamples() >= 3U);
        checkShortFilters(configs.ptr(), configs.nbSamples() / 2U, inputsQ31.ptr(), inputsQ31.nbSamples(),
                          outputQ31.ptr(), outputPos, (q31_t)GUARD_VALUE, stateQ31, srcQ31, dstQ31, scratchQ31,
                          scratchOutUnused,
                          [&](uint16_t numTaps, q31_t *state, uint32_t blockSize) {
                              arm_fir_sparse_init_q31(&instance, numTaps, coefs, state, &tapDelays[2], MAX_DELAY,
                                                     blockSize);
                          },
                          [&](const q31_t *in, q31_t *out, q31_t *scratch, q31_t *scratchOut, uint32_t n) {
                    (void)scratchOut;
                              arm_fir_sparse_q31(&instance, in, out, scratch, n);
                          },
                          [&]() { return instance.stateIndex; });

        ASSERT_TRUE(outputPos == oneTapRefQ31.nbSamples());
        ASSERT_EMPTY_TAIL(outputQ31);
        ASSERT_EQ(outputQ31, oneTapRefQ31);
    }

    void SparseFIR::test_sparse_short_q15()
    {
        const q15_t *coefs = coefsQ15.ptr();
        int32_t *tapDelays = delays.ptr();
        unsigned long outputPos = 0;
        arm_fir_sparse_instance_q15 instance;

        ASSERT_TRUE(configs.nbSamples() % 2U == 0U && delays.nbSamples() >= 3U);
        checkShortFilters(configs.ptr(), configs.nbSamples() / 2U, inputsQ15.ptr(), inputsQ15.nbSamples(),
                          outputQ15.ptr(), outputPos, (q15_t)GUARD_VALUE, stateQ15, srcQ15, dstQ15, scratchQ15,
                          scratchOutQ15,
                          [&](uint16_t numTaps, q15_t *state, uint32_t blockSize) {
                              arm_fir_sparse_init_q15(&instance, numTaps, coefs, state, &tapDelays[2], MAX_DELAY,
                                                     blockSize);
                          },
                          [&](const q15_t *in, q15_t *out, q15_t *scratch, q31_t *scratchOut, uint32_t n) {
                              arm_fir_sparse_q15(&instance, in, out, scratch, scratchOut, n);
                          },
                          [&]() { return instance.stateIndex; });

        ASSERT_TRUE(outputPos == oneTapRefQ15.nbSamples());
        ASSERT_EMPTY_TAIL(outputQ15);
        ASSERT_EQ(outputQ15, oneTapRefQ15);
    }

    void SparseFIR::test_sparse_short_q7()
    {
        const q7_t *coefs = coefsQ7.ptr();
        int32_t *tapDelays = delays.ptr();
        unsigned long outputPos = 0;
        arm_fir_sparse_instance_q7 instance;

        ASSERT_TRUE(configs.nbSamples() % 2U == 0U && delays.nbSamples() >= 3U);
        checkShortFilters(configs.ptr(), configs.nbSamples() / 2U, inputsQ7.ptr(), inputsQ7.nbSamples(),
                          outputQ7.ptr(), outputPos, Q7_CANARY, stateQ7, srcQ7, dstQ7, scratchQ7,
                          scratchOutQ7,
                          [&](uint16_t numTaps, q7_t *state, uint32_t blockSize) {
                              arm_fir_sparse_init_q7(&instance, numTaps, coefs, state, &tapDelays[2], MAX_DELAY,
                                                     blockSize);
                          },
                          [&](const q7_t *in, q7_t *out, q7_t *scratch, q31_t *scratchOut, uint32_t n) {
                              arm_fir_sparse_q7(&instance, in, out, scratch, scratchOut, n);
                          },
                          [&]() { return instance.stateIndex; });

        ASSERT_TRUE(outputPos == oneTapRefQ7.nbSamples());
        ASSERT_EMPTY_TAIL(outputQ7);
        ASSERT_EQ(outputQ7, oneTapRefQ7);
    }

    void SparseFIR::setUp(Testing::testID_t id, std::vector<Testing::param_t>& params,
                          Client::PatternMgr *mgr)
    {
        (void)params;
        switch (id)
        {
        case SparseFIR::TEST_SPARSE_F32_1:
            configs.reload(SparseFIR::CONFIGS_U32_ID, mgr);
            delays.reload(SparseFIR::TAPDELAYS_S32_ID, mgr);
            inputsF32.reload(SparseFIR::INPUTS_F32_ID, mgr);
            coefsF32.reload(SparseFIR::COEFS_F32_ID, mgr);
            refF32.reload(SparseFIR::REFS_F32_ID, mgr);
            outputF32.create(refF32.nbSamples(), SparseFIR::OUT_F32_ID, mgr);
            break;
        case SparseFIR::TEST_SPARSE_Q31_2:
            configs.reload(SparseFIR::CONFIGS_U32_ID, mgr);
            delays.reload(SparseFIR::TAPDELAYS_S32_ID, mgr);
            inputsQ31.reload(SparseFIR::INPUTS_Q31_ID, mgr);
            coefsQ31.reload(SparseFIR::COEFS_Q31_ID, mgr);
            refQ31.reload(SparseFIR::REFS_Q31_ID, mgr);
            outputQ31.create(refQ31.nbSamples(), SparseFIR::OUT_Q31_ID, mgr);
            break;
        case SparseFIR::TEST_SPARSE_Q15_3:
            configs.reload(SparseFIR::CONFIGS_U32_ID, mgr);
            delays.reload(SparseFIR::TAPDELAYS_S32_ID, mgr);
            inputsQ15.reload(SparseFIR::INPUTS_Q15_ID, mgr);
            coefsQ15.reload(SparseFIR::COEFS_Q15_ID, mgr);
            refQ15.reload(SparseFIR::REFS_Q15_ID, mgr);
            outputQ15.create(refQ15.nbSamples(), SparseFIR::OUT_Q15_ID, mgr);
            break;
        case SparseFIR::TEST_SPARSE_Q7_4:
            configs.reload(SparseFIR::CONFIGS_U32_ID, mgr);
            delays.reload(SparseFIR::TAPDELAYS_S32_ID, mgr);
            inputsQ7.reload(SparseFIR::INPUTS_Q7_ID, mgr);
            coefsQ7.reload(SparseFIR::COEFS_Q7_ID, mgr);
            refQ7.reload(SparseFIR::REFS_Q7_ID, mgr);
            outputQ7.create(refQ7.nbSamples(), SparseFIR::OUT_Q7_ID, mgr);
            break;
        case SparseFIR::TEST_SPARSE_SHORT_F32_5:
            configs.reload(SparseFIR::CONFIGS_U32_ID, mgr);
            delays.reload(SparseFIR::TAPDELAYS_S32_ID, mgr);
            inputsF32.reload(SparseFIR::INPUTS_F32_ID, mgr);
            coefsF32.reload(SparseFIR::COEFS_F32_ID, mgr);
            oneTapRefF32.reload(SparseFIR::ONE_TAP_REFS_F32_ID, mgr);
            outputF32.create(oneTapRefF32.nbSamples(), SparseFIR::OUT_F32_ID, mgr);
            break;
        case SparseFIR::TEST_SPARSE_SHORT_Q31_6:
            configs.reload(SparseFIR::CONFIGS_U32_ID, mgr);
            delays.reload(SparseFIR::TAPDELAYS_S32_ID, mgr);
            inputsQ31.reload(SparseFIR::INPUTS_Q31_ID, mgr);
            coefsQ31.reload(SparseFIR::COEFS_Q31_ID, mgr);
            oneTapRefQ31.reload(SparseFIR::ONE_TAP_REFS_Q31_ID, mgr);
            outputQ31.create(oneTapRefQ31.nbSamples(), SparseFIR::OUT_Q31_ID, mgr);
            break;
        case SparseFIR::TEST_SPARSE_SHORT_Q15_7:
            configs.reload(SparseFIR::CONFIGS_U32_ID, mgr);
            delays.reload(SparseFIR::TAPDELAYS_S32_ID, mgr);
            inputsQ15.reload(SparseFIR::INPUTS_Q15_ID, mgr);
            coefsQ15.reload(SparseFIR::COEFS_Q15_ID, mgr);
            oneTapRefQ15.reload(SparseFIR::ONE_TAP_REFS_Q15_ID, mgr);
            outputQ15.create(oneTapRefQ15.nbSamples(), SparseFIR::OUT_Q15_ID, mgr);
            break;
        case SparseFIR::TEST_SPARSE_SHORT_Q7_8:
            configs.reload(SparseFIR::CONFIGS_U32_ID, mgr);
            delays.reload(SparseFIR::TAPDELAYS_S32_ID, mgr);
            inputsQ7.reload(SparseFIR::INPUTS_Q7_ID, mgr);
            coefsQ7.reload(SparseFIR::COEFS_Q7_ID, mgr);
            oneTapRefQ7.reload(SparseFIR::ONE_TAP_REFS_Q7_ID, mgr);
            outputQ7.create(oneTapRefQ7.nbSamples(), SparseFIR::OUT_Q7_ID, mgr);
            break;
        }
    }

    void SparseFIR::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
    {
        switch (id)
        {
        case SparseFIR::TEST_SPARSE_F32_1:
        case SparseFIR::TEST_SPARSE_SHORT_F32_5:
            outputF32.dump(mgr);
            break;
        case SparseFIR::TEST_SPARSE_Q31_2:
        case SparseFIR::TEST_SPARSE_SHORT_Q31_6:
            outputQ31.dump(mgr);
            break;
        case SparseFIR::TEST_SPARSE_Q15_3:
        case SparseFIR::TEST_SPARSE_SHORT_Q15_7:
            outputQ15.dump(mgr);
            break;
        case SparseFIR::TEST_SPARSE_Q7_4:
        case SparseFIR::TEST_SPARSE_SHORT_Q7_8:
            outputQ7.dump(mgr);
            break;
        }
    }
