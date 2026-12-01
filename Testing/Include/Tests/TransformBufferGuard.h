#ifndef TRANSFORM_BUFFER_GUARD_H
#define TRANSFORM_BUFFER_GUARD_H

#include <cmath>
#include <cstdint>
#include <cstring>

#include "Error.h"
#include "arm_math_types.h"
#include "arm_math_types_f16.h"

/*
 Guarded buffers for the transform buffer size tests (Transform Buffer Sizes and its F16 suite).

 Each buffer is placed in an arena that is filled with one byte before the transform runs. The guards are
 the arena bytes before and after the data area; a transform that writes past the size it was given changes
 them. Every check runs the transform twice, with two different fill bytes: a transform that reads past the
 size sees different values in the two runs, and an area the transform does not write keeps the two fills,
 so either difference shows in the hashes of the data areas.
*/
namespace TransformBufferGuard {

constexpr uint32_t kGuardBytes = 64;
constexpr uint32_t kMaxDataBytes = 65536 + 256;
constexpr uint8_t kFills[2] = {0xA5, 0x5A};

inline uint64_t hashBytes(const uint8_t *p, uint32_t n)
{
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < n; i++)
    {
        h = (h ^ p[i]) * 0x100000001b3ULL;
    }
    return h;
}

struct Arena
{
    alignas(16) uint8_t bytes[kGuardBytes + kMaxDataBytes + kGuardBytes];
    uint32_t dataBytes;
    uint8_t fill;

    void prepare(uint32_t nbBytes, uint8_t f)
    {
        dataBytes = nbBytes;
        fill = f;
        memset(bytes, f, sizeof(bytes));
    }

    template <typename T> T *data() { return reinterpret_cast<T *>(bytes + kGuardBytes); }

    bool intact() const
    {
        for (uint32_t i = 0; i < kGuardBytes; i++)
        {
            if (bytes[i] != fill)
            {
                return false;
            }
        }
        for (uint32_t i = kGuardBytes + dataBytes; i < sizeof(bytes); i++)
        {
            if (bytes[i] != fill)
            {
                return false;
            }
        }
        return true;
    }

    uint64_t hash() const { return hashBytes(bytes + kGuardBytes, dataBytes); }
};

/* Bytes for a size function's result, which must be a usable length of T elements. */
template <typename T> uint32_t bytesFor(int32_t size)
{
    ASSERT_TRUE(size > 0);
    ASSERT_TRUE((uint64_t)size * sizeof(T) <= kMaxDataBytes);
    return (uint32_t)size * (uint32_t)sizeof(T);
}

struct Rng
{
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1U) {}
    uint32_t next()
    {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    /* Uniform in [-1, 1). */
    double unit() { return (double)(int32_t)next() / 2147483648.0; }
};

template <typename T> void fillInput(T *p, uint32_t n, uint32_t seed);

template <> inline void fillInput<float64_t>(float64_t *p, uint32_t n, uint32_t seed)
{
    Rng r(seed);
    for (uint32_t i = 0; i < n; i++) p[i] = r.unit();
}

template <> inline void fillInput<float32_t>(float32_t *p, uint32_t n, uint32_t seed)
{
    Rng r(seed);
    for (uint32_t i = 0; i < n; i++) p[i] = (float32_t)r.unit();
}

template <> inline void fillInput<q31_t>(q31_t *p, uint32_t n, uint32_t seed)
{
    Rng r(seed);
    for (uint32_t i = 0; i < n; i++) p[i] = (q31_t)r.next() >> 1;
}

template <> inline void fillInput<q15_t>(q15_t *p, uint32_t n, uint32_t seed)
{
    Rng r(seed);
    for (uint32_t i = 0; i < n; i++) p[i] = (q15_t)((int32_t)r.next() >> 17);
}

#if defined(ARM_FLOAT16_SUPPORTED)
template <> inline void fillInput<float16_t>(float16_t *p, uint32_t n, uint32_t seed)
{
    Rng r(seed);
    for (uint32_t i = 0; i < n; i++) p[i] = (float16_t)r.unit();
}
#endif

/* A change to one element large enough to show in any of the transforms' outputs. */
template <typename T> T perturbed(T v) { return v + (T)0.75; }
template <> inline q31_t perturbed<q31_t>(q31_t v) { return v ^ (q31_t)0x40000000; }
template <> inline q15_t perturbed<q15_t>(q15_t v) { return (q15_t)(v ^ 0x4000); }

/*
 In-place transform: `size` elements are given, the transform's own length is nbIn elements. Fails if the
 transform writes or reads past `size`, or if `size` holds elements the transform does not write.
*/
template <typename T, typename Run>
void checkInPlace(Arena &a, int32_t size, uint32_t nbIn, uint32_t seed, Run run)
{
    const uint32_t bytes = bytesFor<T>(size);
    ASSERT_TRUE(nbIn * sizeof(T) <= kMaxDataBytes);
    uint64_t h[2];
    for (int k = 0; k < 2; k++)
    {
        a.prepare(bytes, kFills[k]);
        fillInput<T>(a.data<T>(), nbIn, seed);
        run(a.data<T>());
        ASSERT_TRUE(a.intact());
        h[k] = a.hash();
    }
    ASSERT_TRUE(h[0] == h[1]);
}

/*
 Out-of-place transform whose output is given `outSize` elements; the input has its fixed length nbIn. Fails
 if the transform writes past either buffer, or if the output holds elements the transform does not write.
*/
template <typename TI, typename TO, typename Run>
void checkOutput(Arena &in, Arena &out, uint32_t nbIn, int32_t outSize, uint32_t seed, Run run)
{
    const uint32_t outBytes = bytesFor<TO>(outSize);
    ASSERT_TRUE(nbIn * sizeof(TI) <= kMaxDataBytes);
    uint64_t h[2];
    for (int k = 0; k < 2; k++)
    {
        in.prepare(nbIn * sizeof(TI), kFills[k]);
        out.prepare(outBytes, kFills[k]);
        fillInput<TI>(in.data<TI>(), nbIn, seed);
        run(in.data<TI>(), out.data<TO>());
        ASSERT_TRUE(in.intact());
        ASSERT_TRUE(out.intact());
        h[k] = out.hash();
    }
    ASSERT_TRUE(h[0] == h[1]);
}

/*
 Out-of-place transform whose input is given `inSize` elements; the output has its fixed length nbOut. Fails
 if the transform reads past the input (the output then depends on the fill), if it does not read the last
 input element (changing it leaves the output as it was), or if it writes past either buffer.
*/
template <typename T, typename Run>
void checkInput(Arena &in, Arena &out, int32_t inSize, uint32_t nbOut, uint32_t seed, Run run)
{
    const uint32_t inBytes = bytesFor<T>(inSize);
    ASSERT_TRUE(nbOut * sizeof(T) <= kMaxDataBytes);
    uint64_t h[3];
    for (int k = 0; k < 3; k++)
    {
        in.prepare(inBytes, kFills[k & 1]);
        out.prepare(nbOut * sizeof(T), kFills[k & 1]);
        T *p = in.data<T>();
        fillInput<T>(p, (uint32_t)inSize, seed);
        if (k == 2)
        {
            p[inSize - 1] = perturbed<T>(p[inSize - 1]);
        }
        run(p, out.data<T>());
        ASSERT_TRUE(in.intact());
        ASSERT_TRUE(out.intact());
        h[k] = out.hash();
    }
    ASSERT_TRUE(h[0] == h[1]);
    ASSERT_TRUE(h[2] != h[0]);
}


/*
 Transform with a scratch buffer of `size` T elements (passed as TB *), an input of nbIn elements (which it
 may modify) and an output of NbOut elements. Fails if it writes past the scratch buffer or the input, leaves
 scratch elements unwritten, or reads past the scratch buffer.
*/
template <typename T, typename TB, uint32_t NbOut, typename Run>
void checkScratch(Arena &in, Arena &tmp, uint32_t nbIn, int32_t size, uint32_t seed, Run run)
{
    const uint32_t bytes = bytesFor<T>(size);
    ASSERT_TRUE(nbIn * sizeof(T) <= kMaxDataBytes);
    T out[2][NbOut];
    uint64_t h[2];
    for (int k = 0; k < 2; k++)
    {
        in.prepare(nbIn * sizeof(T), kFills[k]);
        tmp.prepare(bytes, kFills[k]);
        fillInput<T>(in.data<T>(), nbIn, seed);
        run(in.data<T>(), out[k], tmp.data<TB>());
        ASSERT_TRUE(in.intact());
        ASSERT_TRUE(tmp.intact());
        h[k] = tmp.hash();
    }
    ASSERT_TRUE(h[0] == h[1]);
    ASSERT_TRUE(memcmp(out[0], out[1], sizeof(out[0])) == 0);
}


/* True when v is within the relative bound of want. A NaN or an infinity is not, whatever the math flags. */
inline bool closeTo(double v, double want, double relative)
{
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)
    {
        return false;
    }
    return fabs(v - want) <= relative * fabs(want);
}

/*
 MFCC with one mel filter and one DCT output, run on x[i] = amplitude, -amplitude, ..., whose spectrum is the
 Nyquist bin alone. The scratch buffer has `size` T elements. Fails if the output is not `want` within the
 relative bound, or if the MFCC writes past the scratch buffer or the input.
*/
template <typename T, typename Run>
void checkNyquistBin(Arena &in, Arena &tmp, uint32_t n, int32_t size, T amplitude, double want, double relative,
                     Run run)
{
    const uint32_t bytes = bytesFor<T>(size);
    ASSERT_TRUE(n * sizeof(T) <= kMaxDataBytes);
    for (int k = 0; k < 2; k++)
    {
        T out = (T)0;
        in.prepare(n * sizeof(T), kFills[k]);
        tmp.prepare(bytes, kFills[k]);
        T *p = in.data<T>();
        for (uint32_t i = 0; i < n; i++) p[i] = (i & 1U) ? (T)-amplitude : amplitude;
        run(p, &out, tmp.data<T>());
        ASSERT_TRUE(in.intact());
        ASSERT_TRUE(tmp.intact());
        ASSERT_TRUE(closeTo((double)out, want, relative));
    }
}

/* Two mel filters of constant weight covering bins [1, last]. */
inline void mfccFilters(uint32_t pos[2], uint32_t len[2], uint32_t n, uint32_t last)
{
    pos[0] = 1;
    len[0] = n / 4 - 1;
    pos[1] = n / 4;
    len[1] = last + 1 - n / 4;
}

template <typename T> void mfccCoefs(T *window, T *filter, T *dct, uint32_t n, T w, T c, const T (&d)[4])
{
    for (uint32_t i = 0; i < n; i++) window[i] = w;
    for (uint32_t i = 0; i < n; i++) filter[i] = c;
    for (uint32_t i = 0; i < 4; i++) dct[i] = d[i];
}

}

#endif
