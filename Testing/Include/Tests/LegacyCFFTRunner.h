#ifndef LEGACY_CFFT_RUNNER_H
#define LEGACY_CFFT_RUNNER_H

#include "Error.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace LegacyCFFTTest
{

template<typename T>
bool snrAtLeast(const T *ref, const T *val, unsigned long nb, float snr)
{
    double signal = 0.0, error = 0.0;
    for (unsigned long i = 0; i < nb; ++i)
    {
        const double r = ref[i], e = r - static_cast<double>(val[i]);
        signal += r * r;
        error += e * e;
    }
    return signal > 0.0 && signal >= error * std::pow(10.0, snr / 10.0);
}

template<bool Floating, typename T, typename Instance, typename Init, typename Execute>
void run(Client::Pattern<T> &input,
         Client::Pattern<uint32_t> &sizes,
         Client::Pattern<T> &reference,
         Client::LocalPattern<T> &output,
         Init init,
         Execute execute,
         uint32_t invalidLength,
         float absError,
         float relError,
         float snr)
{
    const T *source = input.ptr();
    const T *expected = reference.ptr();
    T *results = output.ptr();
    const uint32_t *config = sizes.ptr();
    const unsigned long count = sizes.nbSamples();
    unsigned long resultOffset = 0;
    const T guard = static_cast<T>(42);
    const unsigned long guardCount = 8;

    ASSERT_TRUE(count > 0 && (count % 2) == 0);
    ASSERT_TRUE(source != NULL && expected != NULL && results != NULL && config != NULL);

    for (uint32_t inverse = 0; inverse < 2; inverse++)
    {
        for (uint32_t bitReverse = 0; bitReverse < 2; bitReverse++)
        {
            for (unsigned long row = 0; row < count; row += 2)
            {
                const uint32_t length = config[row];
                const uint32_t offset = config[row + 1];
                std::vector<T> buffer(2 * length + guardCount, guard);
                Instance instance;

                ASSERT_TRUE(length >= 16 && length <= 4096);
                ASSERT_TRUE(offset <= input.nbSamples() && 2 * length <= input.nbSamples() - offset);
                ASSERT_TRUE(resultOffset <= reference.nbSamples());
                ASSERT_TRUE(2 * length <= reference.nbSamples() - resultOffset);
                ASSERT_TRUE(init(&instance, static_cast<uint16_t>(length),
                                 static_cast<uint8_t>(inverse), static_cast<uint8_t>(bitReverse))
                            == ARM_MATH_SUCCESS);

                std::memcpy(buffer.data(), source + offset, 2 * length * sizeof(T));
                execute(&instance, buffer.data());
                for (unsigned long i = 2 * length; i < buffer.size(); ++i)
                {
                    ASSERT_TRUE(buffer[i] == guard);
                }
                std::copy_n(buffer.data(), 2 * length, results + resultOffset);
                resultOffset += 2 * length;
            }
        }
    }

    ASSERT_TRUE(resultOffset == reference.nbSamples());
    ASSERT_EMPTY_TAIL(output);
    if constexpr (Floating)
    {
        ASSERT_CLOSE_ERROR(output, reference, absError, relError);
        ASSERT_SNR(output, reference, snr);
        // Inverse outputs are scaled by 1/N: the checks above barely see them, so check each transform.
        resultOffset = 0;
        for (uint32_t pass = 0; pass < 4; pass++)
        {
            for (unsigned long row = 0; row < count; row += 2)
            {
                const unsigned long nb = 2 * config[row];
                ASSERT_TRUE(snrAtLeast(expected + resultOffset, results + resultOffset, nb, snr));
                resultOffset += nb;
            }
        }
    }
    else
    {
        ASSERT_EQ(output, reference);
    }

    Instance unsupported;
    ASSERT_TRUE(init(&unsupported, static_cast<uint16_t>(invalidLength), 0, 1)
                == ARM_MATH_ARGUMENT_ERROR);
}

}

#endif
