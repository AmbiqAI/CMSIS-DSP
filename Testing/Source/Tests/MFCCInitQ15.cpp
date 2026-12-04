#include "MFCCInitQ15.h"
#include "MFCCInitCommon.h"
#include "Error.h"
#include "mfccdata.h"

static const MFCCInitTableSet<q15_t> mfccTablesQ15 = {
    mfcc_dct_coefs_config1_q15,
    {mfcc_filter_pos_config1_q15, mfcc_filter_pos_config2_q15, mfcc_filter_pos_config3_q15},
    {mfcc_filter_len_config1_q15, mfcc_filter_len_config2_q15, mfcc_filter_len_config3_q15},
    {mfcc_filter_coefs_config1_q15, mfcc_filter_coefs_config2_q15, mfcc_filter_coefs_config3_q15},
    {mfcc_window_coefs_config1_q15, mfcc_window_coefs_config2_q15, mfcc_window_coefs_config3_q15}
};

static void processMfccQ15(const arm_mfcc_instance_q15 *S, q15_t *src, q15_t *dst, uint32_t fftLen)
{
    std::vector<q31_t> tmp(2U * fftLen);
    std::vector<q15_t> tmp2(2U * fftLen);
#if defined(ARM_MATH_NEON)
    arm_mfcc_q15(S, src, dst, tmp.data(), tmp2.data());
#else
    arm_mfcc_q15(S, src, dst, tmp.data());
#endif
}

void MFCCInitQ15::test_mfcc_init_q15()
{
    const q15_t *x = inputs.ptr();
    auto generic = [](arm_mfcc_instance_q15 *S, const MFCCInitTables<q15_t> &t, uint32_t n) {
        return arm_mfcc_init_q15(S, n, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs, t.filterPos,
                                 t.filterLengths, t.filterCoefs, t.windowCoefs);
    };

    checkMfccInit<arm_mfcc_instance_q15>(32, x, makeMfccInitTables(32, mfccTablesQ15),
        [](auto *S, const auto &t) { return arm_mfcc_init_32_q15(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                 t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccQ15);
    checkMfccInit<arm_mfcc_instance_q15>(64, x + 32, makeMfccInitTables(64, mfccTablesQ15),
        [](auto *S, const auto &t) { return arm_mfcc_init_64_q15(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                 t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccQ15);
    checkMfccInit<arm_mfcc_instance_q15>(128, x + 96, makeMfccInitTables(128, mfccTablesQ15),
        [](auto *S, const auto &t) { return arm_mfcc_init_128_q15(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                  t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccQ15);
    checkMfccInit<arm_mfcc_instance_q15>(256, x + 224, makeMfccInitTables(256, mfccTablesQ15),
        [](auto *S, const auto &t) { return arm_mfcc_init_256_q15(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                  t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccQ15);
    checkMfccInit<arm_mfcc_instance_q15>(512, x + 480, makeMfccInitTables(512, mfccTablesQ15),
        [](auto *S, const auto &t) { return arm_mfcc_init_512_q15(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                  t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccQ15);
    checkMfccInit<arm_mfcc_instance_q15>(1024, x + 992, makeMfccInitTables(1024, mfccTablesQ15),
        [](auto *S, const auto &t) { return arm_mfcc_init_1024_q15(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                   t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccQ15);
    checkMfccInit<arm_mfcc_instance_q15>(2048, x + 2016, makeMfccInitTables(2048, mfccTablesQ15),
        [](auto *S, const auto &t) { return arm_mfcc_init_2048_q15(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                   t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccQ15);
    checkMfccInit<arm_mfcc_instance_q15>(4096, x + 4064, makeMfccInitTables(4096, mfccTablesQ15),
        [](auto *S, const auto &t) { return arm_mfcc_init_4096_q15(S, t.nbMelFilters, t.nbDctOutputs, t.dctCoefs,
                                                                   t.filterPos, t.filterLengths, t.filterCoefs, t.windowCoefs); },
        generic, processMfccQ15);
    ASSERT_TRUE(inputs.nbSamples() == 8160U);
}

void MFCCInitQ15::setUp(Testing::testID_t id, std::vector<Testing::param_t> &params, Client::PatternMgr *mgr)
{
    (void)id;
    (void)params;
    inputs.reload(MFCCInitQ15::INPUTS_Q15_ID, mgr);
}
