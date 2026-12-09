/*
 * Ambiq: shared by ClipExact and ClipExactF16. Each configuration row is a call: its blockSize, the offset of its
 * first input and the index of its bound pair. The outputs are preset to the complement of their references, so an
 * element that is not written fails, and the CLIP_GUARD elements on each side must stay untouched.
 */
#ifndef CLIP_EXACT_COMMON_H
#define CLIP_EXACT_COMMON_H

#include <string.h>
#include "Error.h"

#define CLIP_GUARD 16U
#define CLIP_MAX_N 257U

template<typename T, typename F>
static void runClipCalls(Client::Pattern<uint32_t> &configs, Client::Pattern<T> &inputs, Client::Pattern<T> &bounds,
                         Client::LocalPattern<T> &output, Client::RefPattern<T> &ref, F kernel)
{
    static T buf[CLIP_GUARD + CLIP_MAX_N + CLIP_GUARD];
    static const unsigned char canary = 0x5A;
    const uint32_t *cfg = configs.ptr();
    const T *x = inputs.ptr();
    const T *b = bounds.ptr();
    const T *expected = ref.ptr();
    T *out = output.ptr();
    T *dst = &buf[CLIP_GUARD];
    const unsigned long nbRows = configs.nbSamples() / 3;
    unsigned long pos = 0;

    ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 3 == 0 && bounds.nbSamples() % 2 == 0);
    for (unsigned long r = 0; r < nbRows; r++, cfg += 3)
    {
        const uint32_t n = cfg[0], offset = cfg[1], pair = cfg[2];

        ASSERT_TRUE(n <= CLIP_MAX_N && offset <= inputs.nbSamples() && n <= inputs.nbSamples() - offset);
        ASSERT_TRUE(pair < bounds.nbSamples() / 2);
        ASSERT_TRUE(pos <= ref.nbSamples() && n <= ref.nbSamples() - pos);
        memset(buf, canary, sizeof(buf));
        memcpy(dst, &expected[pos], n * sizeof(T));
        for (uint32_t i = 0; i < n * sizeof(T); i++)
        {
            ((unsigned char *)dst)[i] = (unsigned char)~((unsigned char *)dst)[i];
        }

        kernel(&x[offset], dst, b[2 * pair], b[2 * pair + 1], n);

        for (uint32_t i = 0; i < CLIP_GUARD * sizeof(T); i++)
        {
            ASSERT_TRUE(((unsigned char *)buf)[i] == canary);
            ASSERT_TRUE(((unsigned char *)&dst[n])[i] == canary);
        }
        memcpy(&out[pos], dst, n * sizeof(T));
        ASSERT_TRUE(memcmp(&out[pos], &expected[pos], n * sizeof(T)) == 0);
        pos += n;
    }
    ASSERT_TRUE(pos == ref.nbSamples());
    ASSERT_EMPTY_TAIL(output);
    ASSERT_EQ(output, ref);
}

#endif
