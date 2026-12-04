/* arm_cfft_q15 as its Helium path rounds, in plain C, for the host reference built with
   CMSISDSP_HOST_REFERENCE_ORDER=helium (see ../CMakeLists.txt and fixed_fft.h).

   Radix-4 stages, after one radix-2 stage when the length is not a power of 4. The twiddles of the radix-4 stages
   are those of the Helium tables (arm_mve_tables.c), which are rounded to nearest; those of the plain C path,
   used by the radix-2 stage here, are not. */
#if !defined(CMSISDSP_HOST_REFERENCE_ORDER_HELIUM)
#error "this file is part of the helium-order host reference only"
#endif

#include "dsp/transform_functions.h"

#define Q_BITS 15U
typedef q15_t sample_t;
#include "fixed_fft.h"

/* The inverse's first product rounds to nearest (VQRDMLSDH), in q15 only. */
#define BY2_INVERSE_ROUND ((int64_t)1 << (Q_BITS - 1))

static int32_t to_q(double x)
{
    const double r = floor(x * ((double)Q_MAX + 1.0) + 0.5);

    return (int32_t)((r > (double)Q_MAX) ? (double)Q_MAX : r);
}

static pair_t twiddle(uint32_t k, uint32_t n)
{
    const double angle = 6.283185307179586 * (double)k / (double)n;
    const pair_t w = {to_q(cos(angle)), to_q(-sin(angle))};
    return w;
}

static void radix4(sample_t *p, uint32_t fftLen, uint8_t inverse)
{
    uint32_t n, k, base;

    for (n = fftLen; n >= 4U; n >>= 2U) {
        const uint32_t quarter = n >> 2U;

        for (k = 0U; k < quarter; k++) {
            const pair_t w1 = twiddle(k, n), w2 = twiddle(2U * k, n), w3 = twiddle(3U * k, n);

            for (base = k; base < fftLen; base += n) {
                const pair_t a = load(p, base), b = load(p, base + quarter);
                const pair_t c = load(p, base + 2U * quarter), d = load(p, base + 3U * quarter);
                const pair_t s0 = {half_add(a.re, c.re), half_add(a.im, c.im)};
                const pair_t d0 = {half_sub(a.re, c.re), half_sub(a.im, c.im)};
                const pair_t s1 = {half_add(b.re, d.re), half_add(b.im, d.im)};
                const pair_t d1 = {half_sub(b.re, d.re), half_sub(b.im, d.im)};
                const pair_t sum = {half_add(s0.re, s1.re), half_add(s0.im, s1.im)};
                const pair_t difference = {half_sub(s0.re, s1.re), half_sub(s0.im, s1.im)};
                const pair_t minus_i = {half_add(d0.re, d1.im), half_sub(d0.im, d1.re)};
                const pair_t plus_i = {half_sub(d0.re, d1.im), half_add(d0.im, d1.re)};
                const pair_t second = (inverse != 0U) ? plus_i : minus_i;
                const pair_t third = (inverse != 0U) ? minus_i : plus_i;

                store(p, base, sum);
                if (n == 4U) {
                    store(p, base + quarter, difference);
                    store(p, base + 2U * quarter, second);
                    store(p, base + 3U * quarter, third);
                } else if (inverse != 0U) {
                    store(p, base + quarter, mult_conj(difference, w2));
                    store(p, base + 2U * quarter, mult_conj(second, w1));
                    store(p, base + 3U * quarter, mult_conj(third, w3));
                } else {
                    store(p, base + quarter, mult(difference, w2, 0));
                    store(p, base + 2U * quarter, mult(second, w1, 0));
                    store(p, base + 3U * quarter, mult(third, w3, 0));
                }
            }
        }
    }
}

static void radix4by2(const arm_cfft_instance_q15 *S, sample_t *p, uint8_t inverse)
{
    const uint32_t half = (uint32_t)S->fftLen >> 1U;
    uint32_t k;

    for (k = 0U; k < half; k++) {
        const pair_t x = load(p, k), y = load(p, k + half), w = load(S->pTwiddle, k);
        const pair_t a = {half_add(x.re, 0), half_add(x.im, 0)}, b = {half_add(y.re, 0), half_add(y.im, 0)};
        const pair_t sum = {half_add(a.re, b.re), half_add(a.im, b.im)};
        const pair_t difference = {half_sub(a.re, b.re), half_sub(a.im, b.im)};

        store(p, k, sum);
        store(p, k + half, (inverse != 0U) ? mult(difference, w, BY2_INVERSE_ROUND) : mult_conj(difference, w));
    }
    radix4(p, half, inverse);
    radix4(&p[2U * half], half, inverse);
    /* VSHL: the bits shifted out are lost, not saturated. */
    for (k = 0U; k < 4U * half; k++) {
        p[k] = (sample_t)((uint32_t)p[k] << 1U);
    }
}

void arm_cfft_q15(const arm_cfft_instance_q15 *S, q15_t *p1, uint8_t ifftFlag, uint8_t bitReverseFlag)
{
    uint32_t i;

    switch (S->fftLen) {
    case 16U:
    case 64U:
    case 256U:
    case 1024U:
    case 4096U:
        radix4(p1, S->fftLen, (uint8_t)(ifftFlag == 1U));
        break;
    case 32U:
    case 128U:
    case 512U:
    case 2048U:
        radix4by2(S, p1, (uint8_t)(ifftFlag == 1U));
        break;
    default:
        break;
    }
    if (bitReverseFlag != 0U) {
        for (i = 0U; i + 1U < S->bitRevLength; i += 2U) {
            const uint32_t a = (uint32_t)S->pBitRevTable[i] >> 3U, b = (uint32_t)S->pBitRevTable[i + 1U] >> 3U;
            const pair_t x = load(p1, a), y = load(p1, b);

            store(p1, a, y);
            store(p1, b, x);
        }
    }
}
