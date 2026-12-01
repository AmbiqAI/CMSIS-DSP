#include "TransformBufferSizes.h"
#include <stdio.h>
#include "Error.h"
#include "TransformBufferGuard.h"

/*
 The table tests check every architecture, datatype and length against the tables of
 Documentation/Doxygen/src/transformbuffers.md (an empty entry is 0, 'X' is -1). The guarded tests run each
 transform of this build's architecture (ARM_MATH_DEFAULT_TARGET_ARCH) with a buffer of exactly the size the
 function returns (TransformBufferGuard.h).
*/

#if defined(ARM_MATH_NEON)
#error "TransformBufferSizes has no Neon path: the Neon transforms take separate temporary buffers"
#endif

using namespace TransformBufferGuard;

#define ARCH ARM_MATH_DEFAULT_TARGET_ARCH

#if defined(ARM_MFCC_USE_CFFT)
#define MFCC_USE_CFFT 1U
#else
#define MFCC_USE_CFFT 0U
#endif

namespace {

enum Len { NA, X, LN, L2N, LNP2 };

int32_t expected(Len l, uint32_t n)
{
    switch (l)
    {
        case X:    return -1;
        case LN:   return (int32_t)n;
        case L2N:  return (int32_t)(2 * n);
        case LNP2: return (int32_t)(n + 2);
        default:   return 0;
    }
}

const arm_math_target_arch kArchs[4] = {ARM_MATH_SCALAR_ARCH, ARM_MATH_DSP_EXTENSIONS_ARCH,
                                        ARM_MATH_HELIUM_ARCH, ARM_MATH_NEON_ARCH};
const arm_math_datatype kTypes[5] = {ARM_MATH_F64, ARM_MATH_F32, ARM_MATH_F16, ARM_MATH_Q31, ARM_MATH_Q15};
const uint32_t kTableLengths[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192};
const uint32_t kBufIds[] = {0, 1, 2, 3, 4, 0xFFFFFFFFU};

/* Rows F64, F32, F16, Q31, Q15; columns scalar, DSP extensions, Helium, Neon. */
typedef Len Table[5][4];

const Table kCfftTmp = {{NA, NA, NA, NA}, {NA, NA, NA, L2N}, {NA, NA, NA, L2N}, {NA, NA, NA, L2N},
                        {NA, NA, NA, L2N}};
const Table kCfftOutput = {{L2N, L2N, L2N, L2N}, {L2N, L2N, L2N, L2N}, {L2N, L2N, L2N, L2N},
                           {L2N, L2N, L2N, L2N}, {L2N, L2N, L2N, L2N}};
const Table kRfftTmp = {{NA, NA, NA, NA}, {NA, NA, NA, LN}, {NA, NA, NA, LN}, {NA, NA, NA, L2N},
                        {NA, NA, NA, L2N}};
const Table kRfftOutput = {{LN, LN, LN, LN}, {LN, LN, LN, LN}, {LN, LN, LN, LN}, {L2N, L2N, LNP2, LNP2},
                           {L2N, L2N, LNP2, LNP2}};
const Table kRifftInput = {{LN, LN, LN, LN}, {LN, LN, LN, LN}, {LN, LN, LN, LN}, {LNP2, LNP2, LNP2, LNP2},
                           {LNP2, LNP2, LNP2, LNP2}};
const Table kMfccCfftTmp1 = {{L2N, L2N, L2N, X}, {L2N, L2N, L2N, X}, {L2N, L2N, L2N, X}, {L2N, L2N, L2N, X},
                             {L2N, L2N, L2N, X}};
const Table kMfccCfftTmp2 = {{NA, NA, NA, X}, {NA, NA, NA, X}, {NA, NA, NA, X}, {NA, NA, NA, X},
                             {NA, NA, NA, X}};
const Table kMfccRfftTmp1 = {{LN, LN, LN, LN}, {LN, LN, LN, LN}, {LN, LN, LN, LN}, {L2N, L2N, LNP2, LNP2},
                             {L2N, L2N, LNP2, LNP2}};
const Table &kMfccRfftTmp2 = kRfftTmp;

bool same(const char *name, int a, int d, uint32_t n, int extra, int32_t got, int32_t want)
{
    if (got != want)
    {
        printf("%s arch=%d dt=%d n=%u %d: got %d, documented %d\n", name, (int)kArchs[a], (int)kTypes[d],
               (unsigned)n, extra, (int)got, (int)want);
        return false;
    }
    return true;
}

template <typename F> void checkTable(const char *name, const Table &t, F f)
{
    bool ok = true;
    for (int d = 0; d < 5; d++)
        for (int a = 0; a < 4; a++)
            for (uint32_t n : kTableLengths)
                ok &= same(name, a, d, n, 0, f(kArchs[a], kTypes[d], n), expected(t[d][a], n));
    ASSERT_TRUE(ok);
}

/* A tmp buffer function: buffer 1 follows the table, any other buffer id is not applicable. */
template <typename F> void checkTmpTable(const char *name, const Table &t, F f)
{
    bool ok = true;
    for (int d = 0; d < 5; d++)
        for (int a = 0; a < 4; a++)
            for (uint32_t n : kTableLengths)
                for (uint32_t id : kBufIds)
                    ok &= same(name, a, d, n, (int)id, f(kArchs[a], kTypes[d], n, id),
                               id == 1 ? expected(t[d][a], n) : 0);
    ASSERT_TRUE(ok);
}

const uint32_t kCfftLengths[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
const uint32_t kRfftFastLengths[] = {32, 64, 128, 256, 512, 1024, 2048, 4096};
const uint32_t kRfftQLengths[] = {32, 64, 128, 256, 512, 1024, 2048, 4096, 8192};

Arena arenaA;
Arena arenaB;

template <typename T, typename Init, typename Run>
void cfftGuarded(arm_math_datatype dt, uint8_t ifft, Init init, Run run)
{
    for (uint32_t n : kCfftLengths)
    {
        ASSERT_TRUE(init(n) == ARM_MATH_SUCCESS);
        const int32_t size = ifft ? arm_cifft_output_buffer_size(ARCH, dt, n)
                                  : arm_cfft_output_buffer_size(ARCH, dt, n);
        checkInPlace<T>(arenaA, size, 2 * n, 0x1234U + n, [&](T *p) { run(p, ifft); });
    }
}

constexpr uint32_t kMfccMaxLen = 8192;
constexpr uint32_t kNbMel = 2;
constexpr uint32_t kNbDct = 2;
uint32_t mfccPos[kNbMel];
uint32_t mfccLen[kNbMel];

}

    void TransformBufferSizes::test_cfft_tmp_buffer_size_table()
    {
        checkTmpTable("cfft_tmp", kCfftTmp, arm_cfft_tmp_buffer_size);
    }

    void TransformBufferSizes::test_cfft_output_buffer_size_table()
    {
        checkTable("cfft_output", kCfftOutput, arm_cfft_output_buffer_size);
    }

    void TransformBufferSizes::test_cifft_output_buffer_size_table()
    {
        checkTable("cifft_output", kCfftOutput, arm_cifft_output_buffer_size);
    }

    void TransformBufferSizes::test_rfft_tmp_buffer_size_table()
    {
        checkTmpTable("rfft_tmp", kRfftTmp, arm_rfft_tmp_buffer_size);
    }

    void TransformBufferSizes::test_rfft_output_buffer_size_table()
    {
        checkTable("rfft_output", kRfftOutput, arm_rfft_output_buffer_size);
    }

    void TransformBufferSizes::test_rifft_input_buffer_size_table()
    {
        checkTable("rifft_input", kRifftInput, arm_rifft_input_buffer_size);
    }

    void TransformBufferSizes::test_mfcc_tmp_buffer_size_table()
    {
        for (uint32_t cfft = 0; cfft < 2; cfft++)
        {
            const Table &t1 = cfft ? kMfccCfftTmp1 : kMfccRfftTmp1;
            const Table &t2 = cfft ? kMfccCfftTmp2 : kMfccRfftTmp2;
            bool ok = true;
            for (int d = 0; d < 5; d++)
                for (int a = 0; a < 4; a++)
                    for (uint32_t n : kTableLengths)
                        for (uint32_t id : kBufIds)
                        {
                            int32_t want = 0;
                            if (id == 1)
                                want = expected(t1[d][a], n);
                            else if (id == 2)
                                want = expected(t2[d][a], n);
                            else if (cfft && kArchs[a] == ARM_MATH_NEON_ARCH)
                                want = -1;
                            ok &= same(cfft ? "mfcc_tmp cfft" : "mfcc_tmp rfft", a, d, n, (int)id,
                                       arm_mfcc_tmp_buffer_size(kArchs[a], kTypes[d], n, id, cfft), want);
                        }
            ASSERT_TRUE(ok);
        }
    }

    void TransformBufferSizes::test_cfft_output_f64()
    {
        arm_cfft_instance_f64 S;
        cfftGuarded<float64_t>(ARM_MATH_F64, 0, [&](uint32_t n) { return arm_cfft_init_f64(&S, (uint16_t)n); },
                               [&](float64_t *p, uint8_t f) { arm_cfft_f64(&S, p, f, 1); });
    }

    void TransformBufferSizes::test_cfft_output_f32()
    {
        arm_cfft_instance_f32 S;
        cfftGuarded<float32_t>(ARM_MATH_F32, 0, [&](uint32_t n) { return arm_cfft_init_f32(&S, (uint16_t)n); },
                               [&](float32_t *p, uint8_t f) { arm_cfft_f32(&S, p, f, 1); });
    }

    void TransformBufferSizes::test_cfft_output_q31()
    {
        arm_cfft_instance_q31 S;
        cfftGuarded<q31_t>(ARM_MATH_Q31, 0, [&](uint32_t n) { return arm_cfft_init_q31(&S, (uint16_t)n); },
                           [&](q31_t *p, uint8_t f) { arm_cfft_q31(&S, p, f, 1); });
    }

    void TransformBufferSizes::test_cfft_output_q15()
    {
        arm_cfft_instance_q15 S;
        cfftGuarded<q15_t>(ARM_MATH_Q15, 0, [&](uint32_t n) { return arm_cfft_init_q15(&S, (uint16_t)n); },
                           [&](q15_t *p, uint8_t f) { arm_cfft_q15(&S, p, f, 1); });
    }

    void TransformBufferSizes::test_cifft_output_f64()
    {
        arm_cfft_instance_f64 S;
        cfftGuarded<float64_t>(ARM_MATH_F64, 1, [&](uint32_t n) { return arm_cfft_init_f64(&S, (uint16_t)n); },
                               [&](float64_t *p, uint8_t f) { arm_cfft_f64(&S, p, f, 1); });
    }

    void TransformBufferSizes::test_cifft_output_f32()
    {
        arm_cfft_instance_f32 S;
        cfftGuarded<float32_t>(ARM_MATH_F32, 1, [&](uint32_t n) { return arm_cfft_init_f32(&S, (uint16_t)n); },
                               [&](float32_t *p, uint8_t f) { arm_cfft_f32(&S, p, f, 1); });
    }

    void TransformBufferSizes::test_cifft_output_q31()
    {
        arm_cfft_instance_q31 S;
        cfftGuarded<q31_t>(ARM_MATH_Q31, 1, [&](uint32_t n) { return arm_cfft_init_q31(&S, (uint16_t)n); },
                           [&](q31_t *p, uint8_t f) { arm_cfft_q31(&S, p, f, 1); });
    }

    void TransformBufferSizes::test_cifft_output_q15()
    {
        arm_cfft_instance_q15 S;
        cfftGuarded<q15_t>(ARM_MATH_Q15, 1, [&](uint32_t n) { return arm_cfft_init_q15(&S, (uint16_t)n); },
                           [&](q15_t *p, uint8_t f) { arm_cfft_q15(&S, p, f, 1); });
    }

    void TransformBufferSizes::test_rfft_output_f64()
    {
        for (uint32_t n : kRfftFastLengths)
        {
            arm_rfft_fast_instance_f64 S;
            ASSERT_TRUE(arm_rfft_fast_init_f64(&S, (uint16_t)n) == ARM_MATH_SUCCESS);
            checkOutput<float64_t, float64_t>(arenaA, arenaB, n, arm_rfft_output_buffer_size(ARCH, ARM_MATH_F64, n),
                0x2345U + n, [&](float64_t *in, float64_t *out) { arm_rfft_fast_f64(&S, in, out, 0); });
        }
    }

    void TransformBufferSizes::test_rfft_output_f32()
    {
        for (uint32_t n : kRfftFastLengths)
        {
            arm_rfft_fast_instance_f32 S;
            ASSERT_TRUE(arm_rfft_fast_init_f32(&S, (uint16_t)n) == ARM_MATH_SUCCESS);
            checkOutput<float32_t, float32_t>(arenaA, arenaB, n, arm_rfft_output_buffer_size(ARCH, ARM_MATH_F32, n),
                0x2345U + n, [&](float32_t *in, float32_t *out) { arm_rfft_fast_f32(&S, in, out, 0); });
        }
    }

    void TransformBufferSizes::test_rfft_output_q31()
    {
        for (uint32_t n : kRfftQLengths)
        {
            arm_rfft_instance_q31 S;
            ASSERT_TRUE(arm_rfft_init_q31(&S, n, 0, 1) == ARM_MATH_SUCCESS);
            checkOutput<q31_t, q31_t>(arenaA, arenaB, n, arm_rfft_output_buffer_size(ARCH, ARM_MATH_Q31, n),
                0x2345U + n, [&](q31_t *in, q31_t *out) { arm_rfft_q31(&S, in, out); });
        }
    }

    void TransformBufferSizes::test_rfft_output_q15()
    {
        for (uint32_t n : kRfftQLengths)
        {
            arm_rfft_instance_q15 S;
            ASSERT_TRUE(arm_rfft_init_q15(&S, n, 0, 1) == ARM_MATH_SUCCESS);
            checkOutput<q15_t, q15_t>(arenaA, arenaB, n, arm_rfft_output_buffer_size(ARCH, ARM_MATH_Q15, n),
                0x2345U + n, [&](q15_t *in, q15_t *out) { arm_rfft_q15(&S, in, out); });
        }
    }

    void TransformBufferSizes::test_rifft_input_f64()
    {
        for (uint32_t n : kRfftFastLengths)
        {
            arm_rfft_fast_instance_f64 S;
            ASSERT_TRUE(arm_rfft_fast_init_f64(&S, (uint16_t)n) == ARM_MATH_SUCCESS);
            checkInput<float64_t>(arenaA, arenaB, arm_rifft_input_buffer_size(ARCH, ARM_MATH_F64, n), n,
                0x3456U + n, [&](float64_t *in, float64_t *out) { arm_rfft_fast_f64(&S, in, out, 1); });
        }
    }

    void TransformBufferSizes::test_rifft_input_f32()
    {
        for (uint32_t n : kRfftFastLengths)
        {
            arm_rfft_fast_instance_f32 S;
            ASSERT_TRUE(arm_rfft_fast_init_f32(&S, (uint16_t)n) == ARM_MATH_SUCCESS);
            checkInput<float32_t>(arenaA, arenaB, arm_rifft_input_buffer_size(ARCH, ARM_MATH_F32, n), n,
                0x3456U + n, [&](float32_t *in, float32_t *out) { arm_rfft_fast_f32(&S, in, out, 1); });
        }
    }

    void TransformBufferSizes::test_rifft_input_q31()
    {
        for (uint32_t n : kRfftQLengths)
        {
            arm_rfft_instance_q31 S;
            ASSERT_TRUE(arm_rfft_init_q31(&S, n, 1, 1) == ARM_MATH_SUCCESS);
            checkInput<q31_t>(arenaA, arenaB, arm_rifft_input_buffer_size(ARCH, ARM_MATH_Q31, n), n,
                0x3456U + n, [&](q31_t *in, q31_t *out) { arm_rfft_q31(&S, in, out); });
        }
    }

    void TransformBufferSizes::test_rifft_input_q15()
    {
        for (uint32_t n : kRfftQLengths)
        {
            arm_rfft_instance_q15 S;
            ASSERT_TRUE(arm_rfft_init_q15(&S, n, 1, 1) == ARM_MATH_SUCCESS);
            checkInput<q15_t>(arenaA, arenaB, arm_rifft_input_buffer_size(ARCH, ARM_MATH_Q15, n), n,
                0x3456U + n, [&](q15_t *in, q15_t *out) { arm_rfft_q15(&S, in, out); });
        }
    }

namespace {
float32_t mfccWindowF32[kMfccMaxLen], mfccFilterF32[kMfccMaxLen], mfccDctF32[4];
q31_t mfccWindowQ31[kMfccMaxLen], mfccFilterQ31[kMfccMaxLen], mfccDctQ31[4];
q15_t mfccWindowQ15[kMfccMaxLen], mfccFilterQ15[kMfccMaxLen], mfccDctQ15[4];

}

    void TransformBufferSizes::mfccTmpF32(bool nyquist)
    {
        const float32_t dct[4] = {0.5f, 0.25f, -0.25f, 0.5f};
        for (uint32_t n : kRfftFastLengths)
        {
            arm_mfcc_instance_f32 S;
            mfccFilters(mfccPos, mfccLen, n, nyquist ? n / 2 : n / 2 - 1);
            mfccCoefs<float32_t>(mfccWindowF32, mfccFilterF32, mfccDctF32, n, 0.5f, 0.25f, dct);
            ASSERT_TRUE(arm_mfcc_init_f32(&S, n, kNbMel, kNbDct, mfccDctF32, mfccPos, mfccLen, mfccFilterF32,
                                          mfccWindowF32) == ARM_MATH_SUCCESS);
            const int32_t size = arm_mfcc_tmp_buffer_size(ARCH, ARM_MATH_F32, n, 1, MFCC_USE_CFFT);
            checkScratch<float32_t, float32_t, kNbDct>(arenaA, arenaB, n, size, 0x4567U + n,
                [&](float32_t *src, float32_t *dst, float32_t *tmp) { arm_mfcc_f32(&S, src, dst, tmp); });
        }
    }

    void TransformBufferSizes::test_mfcc_tmp_f32()
    {
        mfccTmpF32(false);
    }

    void TransformBufferSizes::test_mfcc_tmp_nyquist_f32()
    {
        mfccTmpF32(true);
    }

    void TransformBufferSizes::test_mfcc_nyquist_bin_f32()
    {
        /* A window of 0.5, an input of amplitude 0.25 and a mel weight of 0.5 on bin N/2 give N/16 there. */
        const float32_t dct = 0.5f, weight = 0.5f;
        for (uint32_t n : kRfftFastLengths)
        {
            arm_mfcc_instance_f32 S;
            const uint32_t pos = n / 2, len = 1;
            for (uint32_t i = 0; i < n; i++) mfccWindowF32[i] = 0.5f;
            ASSERT_TRUE(arm_mfcc_init_f32(&S, n, 1, 1, &dct, &pos, &len, &weight, mfccWindowF32)
                        == ARM_MATH_SUCCESS);
            const int32_t size = arm_mfcc_tmp_buffer_size(ARCH, ARM_MATH_F32, n, 1, MFCC_USE_CFFT);
            checkNyquistBin<float32_t>(arenaA, arenaB, n, size, 0.25f, 0.5 * log(n / 16.0 + 1.0e-6), 1.2e-3,
                [&](float32_t *src, float32_t *dst, float32_t *tmp) { arm_mfcc_f32(&S, src, dst, tmp); });
        }
    }

    void TransformBufferSizes::test_mfcc_tmp_q31()
    {
        const q31_t dct[4] = {0x40000000, 0x20000000, -0x20000000, 0x40000000};
        for (uint32_t n : kRfftQLengths)
        {
            arm_mfcc_instance_q31 S;
            mfccFilters(mfccPos, mfccLen, n, n / 2);
            mfccCoefs<q31_t>(mfccWindowQ31, mfccFilterQ31, mfccDctQ31, n, 0x40000000, 0x20000000, dct);
            ASSERT_TRUE(arm_mfcc_init_q31(&S, n, kNbMel, kNbDct, mfccDctQ31, mfccPos, mfccLen, mfccFilterQ31,
                                          mfccWindowQ31) == ARM_MATH_SUCCESS);
            const int32_t size = arm_mfcc_tmp_buffer_size(ARCH, ARM_MATH_Q31, n, 1, MFCC_USE_CFFT);
            checkScratch<q31_t, q31_t, kNbDct>(arenaA, arenaB, n, size, 0x4567U + n,
                [&](q31_t *src, q31_t *dst, q31_t *tmp) {
                    ASSERT_TRUE(arm_mfcc_q31(&S, src, dst, tmp) == ARM_MATH_SUCCESS);
                });
        }
    }

    void TransformBufferSizes::test_mfcc_tmp_q15()
    {
        const q15_t dct[4] = {0x4000, 0x2000, -0x2000, 0x4000};
        for (uint32_t n : kRfftQLengths)
        {
            arm_mfcc_instance_q15 S;
            mfccFilters(mfccPos, mfccLen, n, n / 2);
            mfccCoefs<q15_t>(mfccWindowQ15, mfccFilterQ15, mfccDctQ15, n, 0x4000, 0x2000, dct);
            ASSERT_TRUE(arm_mfcc_init_q15(&S, n, kNbMel, kNbDct, mfccDctQ15, mfccPos, mfccLen, mfccFilterQ15,
                                          mfccWindowQ15) == ARM_MATH_SUCCESS);
            /* The size is in q15 elements; the MFCC takes the buffer as q31_t *. */
            const int32_t size = arm_mfcc_tmp_buffer_size(ARCH, ARM_MATH_Q15, n, 1, MFCC_USE_CFFT);
            checkScratch<q15_t, q31_t, kNbDct>(arenaA, arenaB, n, size, 0x4567U + n,
                [&](q15_t *src, q15_t *dst, q31_t *tmp) {
                    ASSERT_TRUE(arm_mfcc_q15(&S, src, dst, tmp) == ARM_MATH_SUCCESS);
                });
        }
    }

    void TransformBufferSizes::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)params;
        (void)mgr;
    }

    void TransformBufferSizes::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)mgr;
    }
