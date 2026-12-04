#include "MFCCInitF32.h"
#include "MFCCInitCommon.h"
#include "Error.h"
#include "mfccdata.h"

static const MFCCInitTableSet<float32_t> mfccTablesF32 = {
    mfcc_dct_coefs_config1_f32,
    {mfcc_filter_pos_config1_f32, mfcc_filter_pos_config2_f32, mfcc_filter_pos_config3_f32},
    {mfcc_filter_len_config1_f32, mfcc_filter_len_config2_f32, mfcc_filter_len_config3_f32},
    {mfcc_filter_coefs_config1_f32, mfcc_filter_coefs_config2_f32, mfcc_filter_coefs_config3_f32},
    {mfcc_window_coefs_config1_f32, mfcc_window_coefs_config2_f32, mfcc_window_coefs_config3_f32}
};

static void processMfccF32(const arm_mfcc_instance_f32 *S, float32_t *src, float32_t *dst, uint32_t fftLen)
{
    std::vector<float32_t> tmp(2U * fftLen), tmp2(2U * fftLen);
#if defined(ARM_MATH_NEON)
    arm_mfcc_f32(S, src, dst, tmp.data(), tmp2.data());
#else
    arm_mfcc_f32(S, src, dst, tmp.data());
#endif
}

void MFCCInitF32::test_mfcc_init_f32()
{
    const float32_t *x = inputs.ptr();
    auto generic = [](arm_mfcc_instance_f32 *S, const MFCCInitTables<float32_t> &t, uint32_t n) {
        return arm_mfcc_init_f32(S, n, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs, t.filterPos,
                                 t.filterLengths, t.filterCoefs, t.windowCoefs);
    };

    checkMfccInit<arm_mfcc_instance_f32>(32, x, makeMfccInitTables(32, mfccTablesF32),
        [](auto *S, const auto &t) { return arm_mfcc_init_32_f32(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                 t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF32);
    checkMfccInit<arm_mfcc_instance_f32>(64, x + 32, makeMfccInitTables(64, mfccTablesF32),
        [](auto *S, const auto &t) { return arm_mfcc_init_64_f32(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                 t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF32);
    checkMfccInit<arm_mfcc_instance_f32>(128, x + 96, makeMfccInitTables(128, mfccTablesF32),
        [](auto *S, const auto &t) { return arm_mfcc_init_128_f32(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                  t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF32);
    checkMfccInit<arm_mfcc_instance_f32>(256, x + 224, makeMfccInitTables(256, mfccTablesF32),
        [](auto *S, const auto &t) { return arm_mfcc_init_256_f32(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                  t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF32);
    checkMfccInit<arm_mfcc_instance_f32>(512, x + 480, makeMfccInitTables(512, mfccTablesF32),
        [](auto *S, const auto &t) { return arm_mfcc_init_512_f32(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                  t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF32);
    checkMfccInit<arm_mfcc_instance_f32>(1024, x + 992, makeMfccInitTables(1024, mfccTablesF32),
        [](auto *S, const auto &t) { return arm_mfcc_init_1024_f32(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                   t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF32);
    checkMfccInit<arm_mfcc_instance_f32>(2048, x + 2016, makeMfccInitTables(2048, mfccTablesF32),
        [](auto *S, const auto &t) { return arm_mfcc_init_2048_f32(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                   t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF32);
    checkMfccInit<arm_mfcc_instance_f32>(4096, x + 4064, makeMfccInitTables(4096, mfccTablesF32),
        [](auto *S, const auto &t) { return arm_mfcc_init_4096_f32(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                   t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF32);
    ASSERT_TRUE(inputs.nbSamples() == 8160U);
}

void MFCCInitF32::setUp(Testing::testID_t id, std::vector<Testing::param_t> &params, Client::PatternMgr *mgr)
{
    (void)id;
    (void)params;
    inputs.reload(MFCCInitF32::INPUTS_F32_ID, mgr);
}
