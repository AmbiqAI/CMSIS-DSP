#include "LatticeFilters.h"
#include <string.h>
#include "Error.h"

#define MAX_STAGES 9U
#define MAX_BLOCK 33U
#define MAX_STATE (MAX_STAGES + MAX_BLOCK)
#define MAX_IO (3U * MAX_BLOCK)
#define MAX_COEFS (MAX_STAGES + 1U)
#define GUARD 8U
#define ROW_SIZE 7U
#define CANARY 23130
/* With u=2^-24, 9 stages have 18 multiply-add expressions (36 scalar roundings).
 * Propagating each operation's u*|term| error through the longest 99-sample state history,
 * then including float32 reference rounding, bounds 2*|error|/|reference| by 1.465e-6. */
#define FIR_FLOAT_REL_ERROR (1.5e-6f)
/* The nine IIR stages and final ladder term use at most 56 scalar roundings. Subtraction is
 * ill-conditioned (worst condition 1204.7 in these patterns), so a stage-count-only relative
 * bound is unsuitable. Propagating each multiply/add roundoff
 * u*|term| through the 3-call state recurrence and summing |sensitivity|*u*|term|, including
 * the ladder terms (worst sum condition 11.04), bounds 2*|error|/|reference| by 2.9845e-5. */
#define IIR_FLOAT_REL_ERROR (3.1e-5f)

template <typename T>
static void fillBuffer(T *buffer, uint32_t count, T value)
{
    for (uint32_t i = 0; i < count; ++i)
    {
        buffer[i] = value;
    }
}

template <typename T>
static void checkGuards(const T *buffer, uint32_t size, uint32_t used)
{
    for (uint32_t i = 0; i < GUARD; ++i)
    {
        ASSERT_TRUE(buffer[i] == static_cast<T>(CANARY));
        ASSERT_TRUE(buffer[GUARD + used + i] == static_cast<T>(CANARY));
    }
    for (uint32_t i = GUARD + used + GUARD; i < size; ++i)
    {
        ASSERT_TRUE(buffer[i] == static_cast<T>(CANARY));
    }
}

template <typename T, typename Instance, typename Init, typename Process>
static void runFirCases(Client::Pattern<uint32_t>& configs,
                        Client::Pattern<T>& inputs,
                        Client::Pattern<T>& coefs,
                        Client::Pattern<T>& refs,
                        Client::LocalPattern<T>& output,
                        Init initialize, Process process)
{
    const uint32_t *cfg = configs.ptr();
    const T *allInputs = inputs.ptr();
    const T *allCoefs = coefs.ptr();
    T *results = output.ptr();

    ASSERT_TRUE(configs.nbSamples() % ROW_SIZE == 0U);
    for (unsigned long row = 0; row < configs.nbSamples() / ROW_SIZE; ++row, cfg += ROW_SIZE)
    {
        const uint32_t stages = cfg[0], block = cfg[1], inputOffset = cfg[2];
        const uint32_t coefOffset = cfg[3], outputOffset = cfg[5];
        const uint32_t total = 3U * block;
        const uint32_t stateSize = stages;
        alignas(16) T state[GUARD + MAX_STATE + GUARD];
        alignas(16) T source[GUARD + MAX_IO + GUARD];
        alignas(16) T destination[GUARD + MAX_IO + GUARD];
        alignas(16) T coefficients[GUARD + MAX_COEFS + GUARD];
        T stateSnapshot[GUARD + MAX_STATE + GUARD];
        T destinationSnapshot[GUARD + MAX_IO + GUARD];
        Instance instance;

        ASSERT_TRUE(stages >= 1U && stages <= MAX_STAGES);
        ASSERT_TRUE((block >= 1U && block <= 9U) || (block >= 31U && block <= MAX_BLOCK));
        ASSERT_TRUE(total <= MAX_IO && inputOffset <= inputs.nbSamples() &&
                    total <= inputs.nbSamples() - inputOffset);
        ASSERT_TRUE(coefOffset <= coefs.nbSamples() && stages <= coefs.nbSamples() - coefOffset);
        ASSERT_TRUE(outputOffset <= refs.nbSamples() && total <= refs.nbSamples() - outputOffset);

        fillBuffer(state, GUARD + MAX_STATE + GUARD, static_cast<T>(CANARY));
        fillBuffer(source, GUARD + MAX_IO + GUARD, static_cast<T>(CANARY));
        fillBuffer(destination, GUARD + MAX_IO + GUARD, static_cast<T>(CANARY));
        fillBuffer(coefficients, GUARD + MAX_COEFS + GUARD, static_cast<T>(0));
        memcpy(&source[GUARD], &allInputs[inputOffset], total * sizeof(T));
        memcpy(&coefficients[GUARD], &allCoefs[coefOffset], stages * sizeof(T));

        initialize(&instance, static_cast<uint16_t>(stages), &coefficients[GUARD], &state[GUARD]);
        process(&instance, &source[GUARD], &destination[GUARD], block);
        memcpy(stateSnapshot, state, sizeof(state));
        memcpy(destinationSnapshot, destination, sizeof(destination));
        process(&instance, &source[GUARD + block], &destination[GUARD + block], 0U);
        ASSERT_TRUE(memcmp(stateSnapshot, state, sizeof(state)) == 0);
        ASSERT_TRUE(memcmp(destinationSnapshot, destination, sizeof(destination)) == 0);
        process(&instance, &source[GUARD + block], &destination[GUARD + block], block);
        process(&instance, &source[GUARD + 2U * block], &destination[GUARD + 2U * block], block);

        checkGuards(state, GUARD + MAX_STATE + GUARD, stateSize);
        checkGuards(source, GUARD + MAX_IO + GUARD, total);
        checkGuards(destination, GUARD + MAX_IO + GUARD, total);
        ASSERT_TRUE(memcmp(&source[GUARD], &allInputs[inputOffset], total * sizeof(T)) == 0);
        ASSERT_TRUE(outputOffset <= output.nbSamples() && total <= output.nbSamples() - outputOffset);
        memcpy(&results[outputOffset], &destination[GUARD], total * sizeof(T));
    }
    ASSERT_EMPTY_TAIL(output);
}

template <typename T, typename Instance, typename Init, typename Process>
static void runIirCases(Client::Pattern<uint32_t>& configs,
                        Client::Pattern<T>& inputs,
                        Client::Pattern<T>& coefs,
                        Client::Pattern<T>& ladder,
                        Client::Pattern<T>& refs,
                        Client::LocalPattern<T>& output,
                        Init initialize, Process process,
                        bool separateCalls = true)
{
    const uint32_t *cfg = configs.ptr();
    const T *allInputs = inputs.ptr();
    const T *allCoefs = coefs.ptr();
    const T *allLadder = ladder.ptr();
    T *results = output.ptr();

    ASSERT_TRUE(configs.nbSamples() % ROW_SIZE == 0U);
    for (unsigned long row = 0; row < configs.nbSamples() / ROW_SIZE; ++row, cfg += ROW_SIZE)
    {
        const uint32_t stages = cfg[0], block = cfg[1], inputOffset = cfg[2];
        const uint32_t coefOffset = cfg[3], ladderOffset = cfg[4], outputOffset = cfg[5];
        const uint32_t total = 3U * block;
        const uint32_t processingBlock = separateCalls ? block : total;
        const uint32_t stateSize = stages + processingBlock;
        alignas(16) T state[GUARD + MAX_STAGES + MAX_IO + GUARD];
        alignas(16) T source[GUARD + MAX_IO + GUARD];
        alignas(16) T destination[GUARD + MAX_IO + GUARD];
        alignas(16) T coefficients[GUARD + MAX_COEFS + GUARD];
        alignas(16) T ladderCoefficients[GUARD + MAX_COEFS + GUARD];
        alignas(16) T zeroState[GUARD + MAX_STATE + GUARD];
        T stateSnapshot[GUARD + MAX_STAGES + MAX_IO + GUARD];
        T destinationSnapshot[GUARD + MAX_IO + GUARD];
        Instance zeroInstance;
        Instance instance;

        ASSERT_TRUE(stages >= 1U && stages <= MAX_STAGES);
        ASSERT_TRUE((block >= 1U && block <= 9U) || (block >= 31U && block <= MAX_BLOCK));
        ASSERT_TRUE(stateSize <= MAX_STAGES + MAX_IO && total <= MAX_IO);
        ASSERT_TRUE(inputOffset <= inputs.nbSamples() && total <= inputs.nbSamples() - inputOffset);
        ASSERT_TRUE(coefOffset <= coefs.nbSamples() && stages <= coefs.nbSamples() - coefOffset);
        ASSERT_TRUE(ladderOffset <= ladder.nbSamples() && stages + 1U <= ladder.nbSamples() - ladderOffset);
        ASSERT_TRUE(outputOffset <= refs.nbSamples() && total <= refs.nbSamples() - outputOffset);

        fillBuffer(state, sizeof(state) / sizeof(state[0]), static_cast<T>(CANARY));
        fillBuffer(source, GUARD + MAX_IO + GUARD, static_cast<T>(CANARY));
        fillBuffer(destination, GUARD + MAX_IO + GUARD, static_cast<T>(CANARY));
        fillBuffer(coefficients, GUARD + MAX_COEFS + GUARD, static_cast<T>(0));
        fillBuffer(ladderCoefficients, GUARD + MAX_COEFS + GUARD, static_cast<T>(0));
        memcpy(&source[GUARD], &allInputs[inputOffset], total * sizeof(T));
        memcpy(&coefficients[GUARD], &allCoefs[coefOffset], stages * sizeof(T));
        memcpy(&ladderCoefficients[GUARD], &allLadder[ladderOffset], (stages + 1U) * sizeof(T));

        fillBuffer(zeroState, GUARD + MAX_STATE + GUARD, static_cast<T>(CANARY));
        initialize(&zeroInstance, static_cast<uint16_t>(stages), &coefficients[GUARD],
                   &ladderCoefficients[GUARD], &zeroState[GUARD], 0U);
        checkGuards(zeroState, GUARD + MAX_STATE + GUARD, stages);
        for (uint32_t i = 0; i < stages; ++i)
        {
            ASSERT_TRUE(zeroState[GUARD + i] == static_cast<T>(0));
        }

        initialize(&instance, static_cast<uint16_t>(stages), &coefficients[GUARD],
                   &ladderCoefficients[GUARD], &state[GUARD], processingBlock);
        process(&instance, &source[GUARD], &destination[GUARD], separateCalls ? block : total);
        memcpy(stateSnapshot, state, sizeof(state));
        memcpy(destinationSnapshot, destination, sizeof(destination));
        const uint32_t zeroOffset = separateCalls ? block : total;
        process(&instance, &source[GUARD + zeroOffset], &destination[GUARD + zeroOffset], 0U);
        ASSERT_TRUE(memcmp(stateSnapshot, state, sizeof(state)) == 0);
        ASSERT_TRUE(memcmp(destinationSnapshot, destination, sizeof(destination)) == 0);
        if (separateCalls)
        {
            process(&instance, &source[GUARD + block], &destination[GUARD + block], block);
            process(&instance, &source[GUARD + 2U * block], &destination[GUARD + 2U * block], block);
        }

        checkGuards(state, GUARD + MAX_STAGES + MAX_IO + GUARD, stateSize);
        checkGuards(source, GUARD + MAX_IO + GUARD, total);
        checkGuards(destination, GUARD + MAX_IO + GUARD, total);
        ASSERT_TRUE(memcmp(&source[GUARD], &allInputs[inputOffset], total * sizeof(T)) == 0);
        ASSERT_TRUE(outputOffset <= output.nbSamples() && total <= output.nbSamples() - outputOffset);
        memcpy(&results[outputOffset], &destination[GUARD], total * sizeof(T));
    }
    ASSERT_EMPTY_TAIL(output);
}

    void LatticeFilters::test_fir_f32()
    {
        runFirCases<float32_t, arm_fir_lattice_instance_f32>(
            configs, inputsFirF32, coefsF32, refsFirF32, outputF32,
            [](arm_fir_lattice_instance_f32 *s, uint16_t n, const float32_t *c, float32_t *state)
            { arm_fir_lattice_init_f32(s, n, c, state); },
            [](const arm_fir_lattice_instance_f32 *s, const float32_t *src, float32_t *dst, uint32_t n)
            { arm_fir_lattice_f32(s, src, dst, n); });
        ASSERT_REL_ERROR(outputF32, refsFirF32, FIR_FLOAT_REL_ERROR);
    }

    void LatticeFilters::test_fir_q15()
    {
        runFirCases<q15_t, arm_fir_lattice_instance_q15>(
            configs, inputsFirQ15, coefsQ15, refsFirQ15, outputQ15,
            [](arm_fir_lattice_instance_q15 *s, uint16_t n, const q15_t *c, q15_t *state)
            { arm_fir_lattice_init_q15(s, n, (q15_t *)c, state); },
            [](const arm_fir_lattice_instance_q15 *s, const q15_t *src, q15_t *dst, uint32_t n)
            { arm_fir_lattice_q15(s, src, dst, n); });
        ASSERT_EQ(outputQ15, refsFirQ15);
        ASSERT_TRUE(outputQ15.ptr()[outputQ15.nbSamples() - 1U] == (q15_t)0x7FFF);
    }

    void LatticeFilters::test_fir_q31()
    {
        runFirCases<q31_t, arm_fir_lattice_instance_q31>(
            configs, inputsFirQ31, coefsQ31, refsFirQ31, outputQ31,
            [](arm_fir_lattice_instance_q31 *s, uint16_t n, const q31_t *c, q31_t *state)
            { arm_fir_lattice_init_q31(s, n, (q31_t *)c, state); },
            [](const arm_fir_lattice_instance_q31 *s, const q31_t *src, q31_t *dst, uint32_t n)
            { arm_fir_lattice_q31(s, src, dst, n); });
        ASSERT_EQ(outputQ31, refsFirQ31);
    }

    void LatticeFilters::test_iir_f32()
    {
        runIirCases<float32_t, arm_iir_lattice_instance_f32>(
            configs, inputsIirF32, coefsF32, ladderF32, refsIirF32, outputF32,
            [](arm_iir_lattice_instance_f32 *s, uint16_t n, float32_t *k, float32_t *v,
               float32_t *state, uint32_t block)
            { arm_iir_lattice_init_f32(s, n, k, v, state, block); },
            [](const arm_iir_lattice_instance_f32 *s, const float32_t *src, float32_t *dst, uint32_t n)
            { arm_iir_lattice_f32(s, src, dst, n); });
        ASSERT_REL_ERROR(outputF32, refsIirF32, IIR_FLOAT_REL_ERROR);
    }

    void LatticeFilters::test_iir_q15()
    {
        runIirCases<q15_t, arm_iir_lattice_instance_q15>(
            configs, inputsIirQ15, coefsQ15, ladderQ15, refsIirQ15, outputQ15,
            [](arm_iir_lattice_instance_q15 *s, uint16_t n, q15_t *k, q15_t *v, q15_t *state, uint32_t block)
            { arm_iir_lattice_init_q15(s, n, k, v, state, block); },
            [](const arm_iir_lattice_instance_q15 *s, const q15_t *src, q15_t *dst, uint32_t n)
            { arm_iir_lattice_q15(s, src, dst, n); }, false);
        ASSERT_EQ(outputQ15, refsIirQ15);
        ASSERT_TRUE(outputQ15.ptr()[outputQ15.nbSamples() - 1U] == (q15_t)0x7FFF);
    }

    void LatticeFilters::test_arm_iir_lattice_q15_defect_1()
    {
        runIirCases<q15_t, arm_iir_lattice_instance_q15>(
            configs, inputsIirQ15, coefsQ15, ladderQ15, refsIirQ15, outputQ15,
            [](arm_iir_lattice_instance_q15 *s, uint16_t n, q15_t *k, q15_t *v, q15_t *state, uint32_t block)
            { arm_iir_lattice_init_q15(s, n, k, v, state, block); },
            [](const arm_iir_lattice_instance_q15 *s, const q15_t *src, q15_t *dst, uint32_t n)
            { arm_iir_lattice_q15(s, src, dst, n); });
        ASSERT_EQ(outputQ15, refsIirQ15);
    }

    void LatticeFilters::test_iir_q31()
    {
        runIirCases<q31_t, arm_iir_lattice_instance_q31>(
            configs, inputsIirQ31, coefsQ31, ladderQ31, refsIirQ31, outputQ31,
            [](arm_iir_lattice_instance_q31 *s, uint16_t n, q31_t *k, q31_t *v, q31_t *state, uint32_t block)
            { arm_iir_lattice_init_q31(s, n, k, v, state, block); },
            [](const arm_iir_lattice_instance_q31 *s, const q31_t *src, q31_t *dst, uint32_t n)
            { arm_iir_lattice_q31(s, src, dst, n); }, false);
        ASSERT_EQ(outputQ31, refsIirQ31);
    }

    void LatticeFilters::test_arm_iir_lattice_q31_defect_1()
    {
        runIirCases<q31_t, arm_iir_lattice_instance_q31>(
            configs, inputsIirQ31, coefsQ31, ladderQ31, refsIirQ31, outputQ31,
            [](arm_iir_lattice_instance_q31 *s, uint16_t n, q31_t *k, q31_t *v, q31_t *state, uint32_t block)
            { arm_iir_lattice_init_q31(s, n, k, v, state, block); },
            [](const arm_iir_lattice_instance_q31 *s, const q31_t *src, q31_t *dst, uint32_t n)
            { arm_iir_lattice_q31(s, src, dst, n); });
        ASSERT_EQ(outputQ31, refsIirQ31);
    }

    void LatticeFilters::setUp(Testing::testID_t id, std::vector<Testing::param_t>& params,
                               Client::PatternMgr *mgr)
    {
        (void)params;
        configs.reload(LatticeFilters::CONFIGS_U32_ID, mgr);

        switch (id)
        {
        case LatticeFilters::TEST_FIR_F32_1:
            inputsFirF32.reload(LatticeFilters::INPUTSFIR_F32_ID, mgr);
            coefsF32.reload(LatticeFilters::COEFS_F32_ID, mgr);
            refsFirF32.reload(LatticeFilters::REFSFIR_F32_ID, mgr);
            outputF32.create(refsFirF32.nbSamples(), LatticeFilters::OUT_F32_ID, mgr);
            break;
        case LatticeFilters::TEST_IIR_F32_2:
            inputsIirF32.reload(LatticeFilters::INPUTSIIR_F32_ID, mgr);
            coefsF32.reload(LatticeFilters::COEFS_F32_ID, mgr);
            ladderF32.reload(LatticeFilters::LADDER_F32_ID, mgr);
            refsIirF32.reload(LatticeFilters::REFSIIR_F32_ID, mgr);
            outputF32.create(refsIirF32.nbSamples(), LatticeFilters::OUT_F32_ID, mgr);
            break;
        case LatticeFilters::TEST_FIR_Q15_3:
            inputsFirQ15.reload(LatticeFilters::INPUTSFIR_Q15_ID, mgr);
            coefsQ15.reload(LatticeFilters::COEFS_Q15_ID, mgr);
            refsFirQ15.reload(LatticeFilters::REFSFIR_Q15_ID, mgr);
            outputQ15.create(refsFirQ15.nbSamples(), LatticeFilters::OUT_Q15_ID, mgr);
            break;
        case LatticeFilters::TEST_IIR_Q15_4:
        case LatticeFilters::TEST_ARM_IIR_LATTICE_Q15_DEFECT_1_7:
            inputsIirQ15.reload(LatticeFilters::INPUTSIIR_Q15_ID, mgr);
            coefsQ15.reload(LatticeFilters::COEFS_Q15_ID, mgr);
            ladderQ15.reload(LatticeFilters::LADDER_Q15_ID, mgr);
            refsIirQ15.reload(LatticeFilters::REFSIIR_Q15_ID, mgr);
            outputQ15.create(refsIirQ15.nbSamples(), LatticeFilters::OUT_Q15_ID, mgr);
            break;
        case LatticeFilters::TEST_FIR_Q31_5:
            inputsFirQ31.reload(LatticeFilters::INPUTSFIR_Q31_ID, mgr);
            coefsQ31.reload(LatticeFilters::COEFS_Q31_ID, mgr);
            refsFirQ31.reload(LatticeFilters::REFSFIR_Q31_ID, mgr);
            outputQ31.create(refsFirQ31.nbSamples(), LatticeFilters::OUT_Q31_ID, mgr);
            break;
        case LatticeFilters::TEST_IIR_Q31_6:
        case LatticeFilters::TEST_ARM_IIR_LATTICE_Q31_DEFECT_1_8:
            inputsIirQ31.reload(LatticeFilters::INPUTSIIR_Q31_ID, mgr);
            coefsQ31.reload(LatticeFilters::COEFS_Q31_ID, mgr);
            ladderQ31.reload(LatticeFilters::LADDER_Q31_ID, mgr);
            refsIirQ31.reload(LatticeFilters::REFSIIR_Q31_ID, mgr);
            outputQ31.create(refsIirQ31.nbSamples(), LatticeFilters::OUT_Q31_ID, mgr);
            break;
        }
    }

    void LatticeFilters::tearDown(Testing::testID_t id, Client::PatternMgr *mgr)
    {
        switch (id)
        {
        case LatticeFilters::TEST_FIR_F32_1:
        case LatticeFilters::TEST_IIR_F32_2:
            outputF32.dump(mgr);
            break;
        case LatticeFilters::TEST_FIR_Q15_3:
        case LatticeFilters::TEST_IIR_Q15_4:
        case LatticeFilters::TEST_ARM_IIR_LATTICE_Q15_DEFECT_1_7:
            outputQ15.dump(mgr);
            break;
        case LatticeFilters::TEST_FIR_Q31_5:
        case LatticeFilters::TEST_IIR_Q31_6:
        case LatticeFilters::TEST_ARM_IIR_LATTICE_Q31_DEFECT_1_8:
            outputQ31.dump(mgr);
            break;
        }
    }
