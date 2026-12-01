/* arm_cmplx_mult_cmplx_f32 as its Helium path rounds it, in plain C, for the host reference built with
   CMSISDSP_HOST_REFERENCE_ORDER=helium (see ../CMakeLists.txt).

   Helium: VCMUL gives (a*c, a*d), each product rounded; VCMLA #90 then adds (-b*d, b*c) fused. The plain C
   path leaves the choice of the fused product to the compiler. */
#if !defined(CMSISDSP_HOST_REFERENCE_ORDER_HELIUM)
#error "this file is part of the helium-order host reference only"
#endif

#include <math.h>

#include "dsp/complex_math_functions.h"

void arm_cmplx_mult_cmplx_f32(const float32_t *pSrcA, const float32_t *pSrcB, float32_t *pDst, uint32_t numSamples)
{
    while (numSamples > 0U) {
        const float32_t a = pSrcA[0], b = pSrcA[1];
        const float32_t c = pSrcB[0], d = pSrcB[1];
        const float32_t re = a * c;
        const float32_t im = a * d;

        pDst[0] = fmaf(-b, d, re);
        pDst[1] = fmaf(b, c, im);
        pSrcA += 2;
        pSrcB += 2;
        pDst += 2;
        numSamples--;
    }
}
