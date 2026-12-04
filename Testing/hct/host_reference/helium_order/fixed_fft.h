/* The arithmetic of the Helium fixed-point FFTs in plain C, for the sources of this directory that stand for them.
   The including file defines Q_BITS (15 or 31) and sample_t (q15_t or q31_t).

   Helium halves at every addition (VHADD, VHSUB, VHCADD) and takes the high half of a doubled sum of two products,
   saturated (VQDMLADH, VQDMLSDH). The plain C and DSP paths round at other places, by a few LSB. */
#ifndef HELIUM_ORDER_FIXED_FFT_H
#define HELIUM_ORDER_FIXED_FFT_H

#include <math.h>
#include <stdint.h>

#define Q_MAX ((int64_t)(((uint64_t)1 << Q_BITS) - 1U))
#define Q_MIN (-Q_MAX - 1)

/* An arithmetic shift, as >> of a negative value is implementation-defined. */
static inline int64_t floor_shift(int64_t x, unsigned bits)
{
    return (x >= 0) ? (x >> bits) : ~(~x >> bits);
}

static inline int32_t half_add(int32_t a, int32_t b)
{
    return (int32_t)floor_shift((int64_t)a + b, 1U);
}

static inline int32_t half_sub(int32_t a, int32_t b)
{
    return (int32_t)floor_shift((int64_t)a - b, 1U);
}

/* (p + q + round) / 2^Q_BITS, rounded down and saturated; the parts are added apart, as p + q can reach 2^63. */
static inline int32_t high_half(int64_t p, int64_t q, int64_t round)
{
    const int64_t low = (p & Q_MAX) + (q & Q_MAX) + round;
    const int64_t r = floor_shift(p, Q_BITS) + floor_shift(q, Q_BITS) + (low >> Q_BITS);

    return (int32_t)((r > Q_MAX) ? Q_MAX : ((r < Q_MIN) ? Q_MIN : r));
}

typedef struct
{
    int32_t re;
    int32_t im;
} pair_t;

static inline pair_t load(const sample_t *p, uint32_t k)
{
    const pair_t x = {p[2U * k], p[2U * k + 1U]};
    return x;
}

static inline void store(sample_t *p, uint32_t k, pair_t x)
{
    p[2U * k] = (sample_t)x.re;
    p[2U * k + 1U] = (sample_t)x.im;
}

/* a * b, then a * conj(b). */
static inline pair_t mult(pair_t a, pair_t b, int64_t round)
{
    const pair_t x = {high_half((int64_t)a.re * b.re, -((int64_t)a.im * b.im), round),
                      high_half((int64_t)a.re * b.im, (int64_t)a.im * b.re, round)};
    return x;
}

static inline pair_t mult_conj(pair_t a, pair_t b)
{
    const pair_t x = {high_half((int64_t)a.re * b.re, (int64_t)a.im * b.im, 0),
                      high_half((int64_t)a.im * b.re, -((int64_t)a.re * b.im), 0)};
    return x;
}

#endif
