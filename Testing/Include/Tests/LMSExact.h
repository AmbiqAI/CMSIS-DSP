#include <cmath>
#include <cstring>
#include "Error.h"
#include "Pattern.h"

/* LMSExact.py propagates gamma_(2*taps+1) dot-product, error, weight and
 * coefficient-update bounds for every sample. Inputs are exact multiples of
 * 1/32, so the energy sum is exact; the resulting float32 error is below
 * 5e-5 for every generated case, including fused or unfused arithmetic. */
inline bool lmsEqual(float a, float b)
{
    uint32_t bits;
    std::memcpy(&bits, &a, sizeof(bits));
    return (bits & 0x7f800000U) != 0x7f800000U && std::fabs(a - b) <= 5.0e-5f;
}
inline bool lmsEqual(q15_t a, q15_t b) { return a == b; }
inline bool lmsEqual(q31_t a, q31_t b) { return a == b; }

template<typename T, typename Init, typename Run>
void lmsCases(Client::Pattern<T>& inputs, Client::Pattern<T>& desired, Client::Pattern<T>& initial,
              Client::Pattern<uint32_t>& configs, Client::Pattern<T>& reference, Client::Pattern<T>& zero,
              Client::LocalPattern<T>& output, Init init, Run run)
{
    T coeff[17] = {}, state[25] = {}, y[9] = {}, e[9] = {};
    unsigned long pos = 0;
    ASSERT_TRUE(configs.nbSamples() % 7 == 0);
    for (unsigned r = 0; r < configs.nbSamples(); r += 7)
    {
        const uint32_t *cfg = configs.ptr() + r;
        const unsigned taps = cfg[0], shift = cfg[1], xo = cfg[2], co = cfg[3];
        ASSERT_TRUE(taps > 0 && taps <= 17 && shift <= 1);
        const unsigned total = cfg[4] + cfg[5] + cfg[6];
        ASSERT_TRUE(xo + total <= inputs.nbSamples() && xo + total <= desired.nbSamples());
        ASSERT_TRUE(co + taps <= initial.nbSamples());
        std::memcpy(coeff, initial.ptr() + co, taps * sizeof(T));
        for (auto &v : state) v = T(1);
        init(taps, coeff, state, shift);
        for (unsigned i = 0; i < taps + 8; ++i) ASSERT_TRUE(state[i] == 0);
        unsigned off = 0;
        for (unsigned j = 0; j < 3; ++j)
        {
            const unsigned n = cfg[4 + j];
            ASSERT_TRUE(n > 0 && n <= 9);
            run(inputs.ptr() + xo + off, desired.ptr() + xo + off, y, e, n);
            ASSERT_TRUE(pos + 2 * n + taps <= reference.nbSamples());
            for (unsigned i = 0; i < n; ++i) output.ptr()[pos++] = y[i];
            for (unsigned i = 0; i < n; ++i) output.ptr()[pos++] = e[i];
            for (unsigned i = 0; i < taps; ++i) output.ptr()[pos++] = coeff[i];
            T savedCoeffs[17], savedState[25], savedY[9], savedE[9];
            std::memcpy(savedCoeffs, coeff, sizeof(coeff));
            std::memcpy(savedState, state, sizeof(state));
            std::memcpy(savedY, y, sizeof(y));
            std::memcpy(savedE, e, sizeof(e));
            run(inputs.ptr() + xo + off, desired.ptr() + xo + off, y, e, 0);
            ASSERT_TRUE(std::memcmp(savedCoeffs, coeff, sizeof(coeff)) == 0);
            ASSERT_TRUE(std::memcmp(savedState, state, sizeof(state)) == 0);
            ASSERT_TRUE(std::memcmp(savedY, y, sizeof(y)) == 0);
            ASSERT_TRUE(std::memcmp(savedE, e, sizeof(e)) == 0);
            off += n;
        }
    }
    ASSERT_TRUE(pos == reference.nbSamples());
    ASSERT_EMPTY_TAIL(output);
    /* numTaps is uint16_t. With zero input and coefficients, every reference is
       zero even at its largest value; the three calls still traverse all taps. */
    ASSERT_TRUE(zero.nbSamples() == 1);
    const unsigned maxTaps = 65535;
    std::vector<T> largeCoeffs(maxTaps, *zero.ptr()), largeState(maxTaps + 8, T(1));
    init(maxTaps, largeCoeffs.data(), largeState.data(), 0);
    for (T v : largeState) ASSERT_TRUE(v == *zero.ptr());
    T x = *zero.ptr(), d = *zero.ptr(), out = T(1), err = T(1);
    for (unsigned call = 0; call < 3; ++call)
    {
        run(&x, &d, &out, &err, 1);
        ASSERT_TRUE(lmsEqual(out, *zero.ptr()) && lmsEqual(err, *zero.ptr()));
        for (T v : largeCoeffs) ASSERT_TRUE(lmsEqual(v, *zero.ptr()));
    }
    for (unsigned long i = 0; i < pos; ++i)
        ASSERT_TRUE(lmsEqual(output.ptr()[i], reference.ptr()[i]));
}
