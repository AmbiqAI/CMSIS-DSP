/* arm_biquad_cascade_df1_f32 as its Helium path computes it, in plain C, for the host reference built with
   CMSISDSP_HOST_REFERENCE_ORDER=helium (see ../CMakeLists.txt).

   Helium reads the coefficients arm_biquad_cascade_df1_mve_init_f32 writes: per stage, eight vectors c[0..7] of
   four lanes (an arm_biquad_mod_coef_f32). Four outputs at a time are lane l of
   c[0]*x3 (VMUL) + c[1]*x2 + c[2]*x1 + c[3]*x0 + c[4]*x[n-1] + c[5]*x[n-2] + c[6]*y[n-1] + c[7]*y[n-2], each
   term after the first fused in that order (VFMA). A tail of one to three samples starts from c[4]*x[n-1] and
   fuses the c[5..7] terms, then c[4 - k]*x[k - 1] .. c[3]*x0 for its k samples. The state is
   {x[n-1], x[n-2], y[n-1], y[n-2]}, as in plain C. */
#if !defined(CMSISDSP_HOST_REFERENCE_ORDER_HELIUM)
#error "this file is part of the helium-order host reference only"
#endif

#include <math.h>

#include "dsp/filtering_functions.h"

#define LANES 4U
#define TERMS 8U

static void terms(float32_t acc[LANES], const float32_t *c, uint32_t first, uint32_t last, const float32_t *v)
{
    uint32_t t, l;

    for (t = first; t <= last; t++) {
        for (l = 0U; l < LANES; l++) {
            acc[l] = fmaf(c[t * LANES + l], v[t], acc[l]);
        }
    }
}

void arm_biquad_cascade_df1_f32(const arm_biquad_casd_df1_inst_f32 *S, const float32_t *pSrc, float32_t *pDst,
                                uint32_t blockSize)
{
    const float32_t *pIn = pSrc;
    const float32_t *c = S->pCoeffs;
    float32_t *pState = S->pState;
    uint32_t stage = S->numStages;

    do {
        float32_t xn1 = pState[0], xn2 = pState[1], yn1 = pState[2], yn2 = pState[3];
        float32_t *pOut = pDst;
        uint32_t sample, l;

        for (sample = blockSize / LANES; sample > 0U; sample--) {
            const float32_t v[TERMS] = {pIn[3], pIn[2], pIn[1], pIn[0], xn1, xn2, yn1, yn2};
            float32_t acc[LANES];

            for (l = 0U; l < LANES; l++) {
                acc[l] = c[l] * v[0];
            }
            terms(acc, c, 1U, TERMS - 1U, v);
            for (l = 0U; l < LANES; l++) {
                pOut[l] = acc[l];
            }
            xn1 = v[0];
            xn2 = v[1];
            yn1 = acc[3];
            yn2 = acc[2];
            pIn += LANES;
            pOut += LANES;
        }
        sample = blockSize % LANES;
        if (sample != 0U) {
            float32_t v[TERMS] = {0.0f, 0.0f, 0.0f, 0.0f, xn1, xn2, yn1, yn2};
            float32_t acc[LANES];
            uint32_t k;

            for (k = 0U; k < sample; k++) {
                v[4U - sample + k] = pIn[sample - 1U - k];
            }
            for (l = 0U; l < LANES; l++) {
                acc[l] = c[4U * LANES + l] * v[4];
            }
            terms(acc, c, 5U, TERMS - 1U, v);
            terms(acc, c, 4U - sample, 3U, v);
            for (k = 0U; k < sample; k++) {
                pOut[k] = acc[k];
            }
            if (sample == 1U) {
                xn2 = xn1;
                yn2 = yn1;
                xn1 = v[3];
                yn1 = acc[0];
            } else {
                xn1 = v[4U - sample];
                xn2 = v[5U - sample];
                yn1 = acc[sample - 1U];
                yn2 = acc[sample - 2U];
            }
        }
        *pState++ = xn1;
        *pState++ = xn2;
        *pState++ = yn1;
        *pState++ = yn2;
        c += TERMS * LANES;
        pIn = pDst;
        stage--;
    } while (stage > 0U);
}
