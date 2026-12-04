/* arm_rfft_q15 as its Helium path rounds, in plain C, for the host reference built with
   CMSISDSP_HOST_REFERENCE_ORDER=helium (see ../CMakeLists.txt and fixed_fft.h).

   The forward transform writes bins 0 to fftLenReal / 2 only, as Helium does; the plain C path writes their
   conjugates too. */
#if !defined(CMSISDSP_HOST_REFERENCE_ORDER_HELIUM)
#error "this file is part of the helium-order host reference only"
#endif

#include "dsp/basic_math_functions.h"
#include "dsp/transform_functions.h"

#define Q_BITS 15U
typedef q15_t sample_t;
#include "fixed_fft.h"

static void split_rfft(const arm_rfft_instance_q15 *S, const sample_t *pSrc, sample_t *pDst, uint32_t n)
{
    const int32_t re = pSrc[0], im = pSrc[1];
    uint32_t i;

    for (i = 1U; i < n; i++) {
        const uint32_t t = i * S->twidCoefRModifier;
        const pair_t a = mult(load(pSrc, i), load(S->pTwiddleAReal, t), 0);
        const pair_t b = mult_conj(load(S->pTwiddleBReal, t), load(pSrc, n - i));
        const pair_t bin = {half_add(a.re, b.re), half_add(a.im, b.im)};

        store(pDst, i, bin);
    }
    pDst[0] = (sample_t)half_add(re, im);
    pDst[1] = 0;
    pDst[2U * n] = (sample_t)half_sub(re, im);
    pDst[2U * n + 1U] = 0;
}

static void split_rifft(const arm_rfft_instance_q15 *S, const sample_t *pSrc, sample_t *pDst, uint32_t n)
{
    uint32_t i;

    for (i = 0U; i < n; i++) {
        const uint32_t t = i * S->twidCoefRModifier;
        const pair_t a = mult_conj(load(pSrc, i), load(S->pTwiddleAReal, t));
        const pair_t b = mult(load(pSrc, n - i), load(S->pTwiddleBReal, t), 0);
        const pair_t bin = {half_add(a.re, b.re), half_sub(a.im, b.im)};

        store(pDst, i, bin);
    }
}

void arm_rfft_q15(const arm_rfft_instance_q15 *S, q15_t *pSrc, q15_t *pDst)
{
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
    const arm_cfft_instance_q15 *cfft = &S->cfftInst;
#else
    const arm_cfft_instance_q15 *cfft = S->pCfft;
#endif
    const uint32_t n = S->fftLenReal >> 1U;

    if (S->ifftFlagR == 1U) {
        split_rifft(S, pSrc, pDst, n);
        arm_cfft_q15(cfft, pDst, S->ifftFlagR, S->bitReverseFlagR);
        arm_shift_q15(pDst, 1, pDst, S->fftLenReal);
    } else {
        arm_cfft_q15(cfft, pSrc, S->ifftFlagR, S->bitReverseFlagR);
        split_rfft(S, pSrc, pDst, n);
    }
}
