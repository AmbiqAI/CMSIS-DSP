#include "MFCCInitF16.h"
#include "MFCCInitCommon.h"
#include "Error.h"
#include "mfccdata_f16.h"

static const MFCCInitTableSet<float16_t> mfccTablesF16 = {
    mfcc_dct_coefs_config1_f16,
    {mfcc_filter_pos_config1_f16, mfcc_filter_pos_config2_f16, mfcc_filter_pos_config3_f16},
    {mfcc_filter_len_config1_f16, mfcc_filter_len_config2_f16, mfcc_filter_len_config3_f16},
    {mfcc_filter_coefs_config1_f16, mfcc_filter_coefs_config2_f16, mfcc_filter_coefs_config3_f16},
    {mfcc_window_coefs_config1_f16, mfcc_window_coefs_config2_f16, mfcc_window_coefs_config3_f16}
};

static void processMfccF16(const arm_mfcc_instance_f16 *S, float16_t *src, float16_t *dst, uint32_t fftLen)
{
    std::vector<float16_t> tmp(2U * fftLen), tmp2(2U * fftLen);
#if defined(ARM_MATH_NEON_FLOAT16) && defined(ARM_FLOAT16_SUPPORTED)
    arm_mfcc_f16(S, src, dst, tmp.data(), tmp2.data());
#else
    arm_mfcc_f16(S, src, dst, tmp.data());
#endif
}

void MFCCInitF16::test_mfcc_init_f16()
{
    const float16_t *x = inputs.ptr();
    auto generic = [](arm_mfcc_instance_f16 *S, const MFCCInitTables<float16_t> &t, uint32_t n) {
        return arm_mfcc_init_f16(S, n, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs, t.filterPos,
                                 t.filterLengths, t.filterCoefs, t.windowCoefs);
    };

    checkMfccInit<arm_mfcc_instance_f16>(32, x, makeMfccInitTables(32, mfccTablesF16),
        [](auto *S, const auto &t) { return arm_mfcc_init_32_f16(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                 t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF16);
    checkMfccInit<arm_mfcc_instance_f16>(64, x + 32, makeMfccInitTables(64, mfccTablesF16),
        [](auto *S, const auto &t) { return arm_mfcc_init_64_f16(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                 t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF16);
    checkMfccInit<arm_mfcc_instance_f16>(128, x + 96, makeMfccInitTables(128, mfccTablesF16),
        [](auto *S, const auto &t) { return arm_mfcc_init_128_f16(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                  t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF16);
    checkMfccInit<arm_mfcc_instance_f16>(256, x + 224, makeMfccInitTables(256, mfccTablesF16),
        [](auto *S, const auto &t) { return arm_mfcc_init_256_f16(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                  t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF16);
    checkMfccInit<arm_mfcc_instance_f16>(512, x + 480, makeMfccInitTables(512, mfccTablesF16),
        [](auto *S, const auto &t) { return arm_mfcc_init_512_f16(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                  t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF16);
    checkMfccInit<arm_mfcc_instance_f16>(1024, x + 992, makeMfccInitTables(1024, mfccTablesF16),
        [](auto *S, const auto &t) { return arm_mfcc_init_1024_f16(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                   t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF16);
    checkMfccInit<arm_mfcc_instance_f16>(2048, x + 2016, makeMfccInitTables(2048, mfccTablesF16),
        [](auto *S, const auto &t) { return arm_mfcc_init_2048_f16(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                   t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF16);
    checkMfccInit<arm_mfcc_instance_f16>(4096, x + 4064, makeMfccInitTables(4096, mfccTablesF16),
        [](auto *S, const auto &t) { return arm_mfcc_init_4096_f16(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                   t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccF16);
    ASSERT_TRUE(inputs.nbSamples() == 8160U);
}

void MFCCInitF16::setUp(Testing::testID_t id, std::vector<Testing::param_t> &params, Client::PatternMgr *mgr)
{
    (void)id;
    (void)params;
    inputs.reload(MFCCInitF16::INPUTS_F16_ID, mgr);
}
