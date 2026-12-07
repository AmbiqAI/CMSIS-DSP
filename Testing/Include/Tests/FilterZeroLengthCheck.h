#ifndef FILTER_ZERO_LENGTH_CHECK_H
#define FILTER_ZERO_LENGTH_CHECK_H

#include <string.h>
#include <stdint.h>

/* Coefficients, state, input and output of a call that must not touch them. */
namespace FilterZeroLengthCheck
{
    const unsigned char CANARY = 0x5A;
    const uint32_t BLOCKS[] = {1U, 4U, 17U};

    struct Buffers
    {
        uint64_t coeffs[32];
        uint64_t state[64];
        uint64_t src[32];
        uint64_t dst[32];
    };

    inline void fill(Buffers &b)
    {
        memset(&b, CANARY, sizeof(b));
    }

    inline bool untouched(const Buffers &b)
    {
        const unsigned char *p = reinterpret_cast<const unsigned char *>(&b);
        for (size_t i = 0; i < sizeof(b); ++i)
        {
            if (p[i] != CANARY)
            {
                return false;
            }
        }
        return true;
    }
}

#endif
