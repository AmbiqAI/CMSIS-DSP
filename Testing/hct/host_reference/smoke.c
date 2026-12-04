/* Calls a few families of the host reference, compiled and linked only from what its manifest says.
   Exits 0 when every result is the exact expected value. With HOST_REFERENCE_ORDER_HELIUM defined it expects
   the helium-order build (CMSISDSP_HOST_REFERENCE_ORDER=helium), whose replaced kernels round and sum as
   their Helium paths do. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "arm_math.h"
#include "arm_math_f16.h"

#ifndef HOST_REFERENCE_F16_PRODUCT_SUM
#error "define HOST_REFERENCE_F16_PRODUCT_SUM as the manifest's float16_type gives it (2050 or 2048)"
#endif

static int failures;

static void expect(int ok, const char *what)
{
    if (!ok) {
        printf("FAIL: %s\n", what);
        failures++;
    }
}

static void basic_math(void)
{
    const float32_t a[5] = {1.0f, -2.0f, 3.5f, 0.0f, 1e30f};
    const float32_t b[5] = {0.5f, 2.0f, -1.5f, -0.0f, 1e30f};
    const float32_t sum[5] = {1.5f, 0.0f, 2.0f, 0.0f, 2e30f};
    float32_t out[5];
    arm_add_f32(a, b, out, 5);
    expect(memcmp(out, sum, sizeof out) == 0, "arm_add_f32");

    const q15_t qa[3] = {32000, -32000, 100};
    const q15_t qb[3] = {1000, -1000, -50};
    const q15_t qsum[3] = {32767, -32768, 50};
    q15_t qout[3];
    arm_add_q15(qa, qb, qout, 3);
    expect(memcmp(qout, qsum, sizeof qout) == 0, "arm_add_q15 saturates");

    const float16_t ha[2] = {(float16_t)1.5f, (float16_t)-0.25f};
    const float16_t hb[2] = {(float16_t)0.5f, (float16_t)0.25f};
    float16_t hout[2];
    arm_add_f16(ha, hb, hout, 2);
    expect((float)hout[0] == 2.0f && (float)hout[1] == 0.0f, "arm_add_f16");

    /* 2048 + (1055/1024)(994/1024) = 2049 + 94 * 2^-20: rounded to half once (fused) it is 2050; rounded to
       float first it is 2049, a tie, and then 2048. The evaluation the manifest's float16_type pins decides. */
    const float16_t da[2] = {(float16_t)2048.0f, (float16_t)1.0302734375f};
    const float16_t db[2] = {(float16_t)1.0f, (float16_t)0.970703125f};
    float16_t dot;
    arm_dot_prod_f16(da, db, 2, &dot);
    expect((float)dot == (float)HOST_REFERENCE_F16_PRODUCT_SUM, "arm_dot_prod_f16 evaluation");

    /* -(1 + 2^-22) + (1 + 2^-23)^2 is 2^-46 when the product and the sum are rounded once, as the Cortex-M
       targets' VFMA does, and 0 when the product is rounded first. */
    const float32_t fa[2] = {1.0f, 0x1.000002p0f};
    const float32_t fb[2] = {-0x1.000004p0f, 0x1.000002p0f};
    float32_t fdot;
    arm_dot_prod_f32(fa, fb, 2, &fdot);
    expect(fdot == 0x1p-46f, "arm_dot_prod_f32 fuses a*b + c");
}

/* A constant of 1 LSB: plain C shifts the inputs right first and loses it, Helium halves sums of equal values and
   keeps it in bin 0. */
#if defined(HOST_REFERENCE_ORDER_HELIUM)
#define FFT_BIN0 1
#define FFT_ROUNDING " halves as Helium does"
#else
#define FFT_BIN0 0
#define FFT_ROUNDING " halves as plain C does"
#endif
#define FIXED_FFT_SMOKE(T)                                                                        \
    do {                                                                                          \
        arm_cfft_instance_##T cfft;                                                               \
        arm_rfft_instance_##T rfft;                                                               \
        T##_t in[32], out[64];                                                                    \
        for (int i = 0; i < 32; i++) {                                                            \
            in[i] = 1;                                                                            \
        }                                                                                         \
        expect(arm_cfft_init_##T(&cfft, 16) == ARM_MATH_SUCCESS, "arm_cfft_init_" #T);            \
        arm_cfft_##T(&cfft, in, 0, 1);                                                            \
        expect(in[0] == FFT_BIN0 && in[1] == FFT_BIN0, "arm_cfft_" #T FFT_ROUNDING);              \
        for (int i = 0; i < 32; i++) {                                                            \
            in[i] = 1;                                                                            \
        }                                                                                         \
        expect(arm_rfft_init_##T(&rfft, 32, 0, 1) == ARM_MATH_SUCCESS, "arm_rfft_init_" #T);      \
        arm_rfft_##T(&rfft, in, out);                                                             \
        expect(out[0] == FFT_BIN0 && out[1] == 0, "arm_rfft_" #T FFT_ROUNDING);                   \
    } while (0)

static void fixed_transform(void)
{
    FIXED_FFT_SMOKE(q15);
    FIXED_FFT_SMOKE(q31);
}

static void matrix(void)
{
    float32_t a_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float32_t b_data[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float32_t c_data[4];
    const float32_t product[4] = {19.0f, 22.0f, 43.0f, 50.0f};
    arm_matrix_instance_f32 a, b, c;
    arm_mat_init_f32(&a, 2, 2, a_data);
    arm_mat_init_f32(&b, 2, 2, b_data);
    arm_mat_init_f32(&c, 2, 2, c_data);
    expect(arm_mat_mult_f32(&a, &b, &c) == ARM_MATH_SUCCESS, "arm_mat_mult_f32 status");
    expect(memcmp(c_data, product, sizeof c_data) == 0, "arm_mat_mult_f32");

    /* A 1x3 by 3x1 complex product, every multiply-add fused in source order as on the targets. A vectorized
       build paired them as one fused and one rounded product, and missed the real part by 0.0625. */
    float32_t x_data[6] = {-21.085138321f, -265.506317139f, -39.420627594f, 216.988510132f, -983.17956543f,
                           614.381591797f};
    float32_t y_data[6] = {-679.41125488f, 243.38092041f, 509.467803955f, 699.698791504f, 464.595245361f,
                           -835.859069824f};
    float32_t z_data[2];
    float32_t re = 0.0f, im = 0.0f;
    for (int k = 0; k < 3; k++) {
        re = fmaf(x_data[2 * k], y_data[2 * k], re);
        im = fmaf(x_data[2 * k + 1], y_data[2 * k], im);
        re = fmaf(-x_data[2 * k + 1], y_data[2 * k + 1], re);
        im = fmaf(x_data[2 * k], y_data[2 * k + 1], im);
    }
    /* Helium keeps the even and the odd columns of A in two partial sums and adds them at the end. */
    float32_t lane_re[2] = {0.0f, 0.0f}, lane_im[2] = {0.0f, 0.0f};
    for (int k = 0; k < 3; k++) {
        lane_re[k & 1] = fmaf(x_data[2 * k], y_data[2 * k], lane_re[k & 1]);
        lane_im[k & 1] = fmaf(x_data[2 * k], y_data[2 * k + 1], lane_im[k & 1]);
        lane_re[k & 1] = fmaf(-x_data[2 * k + 1], y_data[2 * k + 1], lane_re[k & 1]);
        lane_im[k & 1] = fmaf(x_data[2 * k + 1], y_data[2 * k], lane_im[k & 1]);
    }
    const float32_t helium_re = lane_re[0] + lane_re[1], helium_im = lane_im[0] + lane_im[1];
    expect(helium_re != re || helium_im != im, "the complex matrix inputs tell the two orders apart");
    arm_matrix_instance_f32 x, y, z;
    arm_mat_init_f32(&x, 1, 3, x_data);
    arm_mat_init_f32(&y, 3, 1, y_data);
    arm_mat_init_f32(&z, 1, 1, z_data);
    expect(arm_mat_cmplx_mult_f32(&x, &y, &z) == ARM_MATH_SUCCESS, "arm_mat_cmplx_mult_f32 status");
#if defined(HOST_REFERENCE_ORDER_HELIUM)
    expect(z_data[0] == helium_re && z_data[1] == helium_im, "arm_mat_cmplx_mult_f32 sums in helium order");
#else
    expect(z_data[0] == re && z_data[1] == im, "arm_mat_cmplx_mult_f32 fuses each product in source order");
#endif

    /* A 2x7 matrix by a vector. In source order every product is fused into one sum; Helium keeps four partial
       sums, one for each lane, pads the last vector with zeros and adds the lanes in order. */
    float32_t m_data[14] = {-21.085138321f, -265.506317139f, -39.420627594f, 216.988510132f, -983.17956543f,
                            614.381591797f, 7.25f, 1234.5f, -0.001953125f, 88.0625f, -4096.75f, 3.0000002384f,
                            -517.33331299f, 0.33333334327f};
    const float32_t v_data[7] = {-679.41125488f, 243.38092041f, 509.467803955f, 699.698791504f, 464.595245361f,
                                 -835.859069824f, 1.0000001192f};
    float32_t w_data[2];
    float32_t in_order[2], in_lanes[2];
    for (int r = 0; r < 2; r++) {
        float32_t sum = 0.0f;
        float32_t lane[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < 7; c++) {
            sum = fmaf(m_data[7 * r + c], v_data[c], sum);
            lane[c & 3] = fmaf(v_data[c], m_data[7 * r + c], lane[c & 3]);
        }
        in_order[r] = sum;
        in_lanes[r] = ((lane[0] + lane[1]) + lane[2]) + lane[3];
    }
    expect(in_order[0] != in_lanes[0] || in_order[1] != in_lanes[1],
           "the matrix-vector inputs tell the two orders apart");
    arm_matrix_instance_f32 m;
    arm_mat_init_f32(&m, 2, 7, m_data);
    arm_mat_vec_mult_f32(&m, v_data, w_data);
#if defined(HOST_REFERENCE_ORDER_HELIUM)
    expect(memcmp(w_data, in_lanes, sizeof w_data) == 0, "arm_mat_vec_mult_f32 sums in helium order");
#else
    expect(memcmp(w_data, in_order, sizeof w_data) == 0, "arm_mat_vec_mult_f32 sums in source order");
#endif
}

static void complex_math(void)
{
    /* (a + bi)(c + di): Helium rounds a*c and a*d and fuses the other product of each part into it. The plain C
       path leaves the fused product to the compiler, so only the helium-order build has one expected value. */
    const float32_t p[6] = {-21.085138321f, -265.506317139f, 216.988510132f, -39.420627594f, 1.0000001192f,
                            3.0000002384f};
    const float32_t q[6] = {-679.41125488f, 243.38092041f, 699.698791504f, 509.467803955f, 0.33333334327f,
                            -0.11111111194f};
    float32_t out[6], helium[6], other[6];
    for (int k = 0; k < 3; k++) {
        const float32_t a = p[2 * k], b = p[2 * k + 1], c = q[2 * k], d = q[2 * k + 1];
        const float32_t ac = a * c, ad = a * d, bd = b * d, bc = b * c;
        helium[2 * k] = fmaf(-b, d, ac);
        helium[2 * k + 1] = fmaf(b, c, ad);
        other[2 * k] = fmaf(a, c, -bd);
        other[2 * k + 1] = fmaf(a, d, bc);
    }
    expect(memcmp(helium, other, sizeof helium) != 0, "the complex inputs tell the two roundings apart");
    arm_cmplx_mult_cmplx_f32(p, q, out, 3);
#if defined(HOST_REFERENCE_ORDER_HELIUM)
    expect(memcmp(out, helium, sizeof out) == 0, "arm_cmplx_mult_cmplx_f32 rounds as Helium does");
#else
    for (int k = 0; k < 6; k++) {
        expect(out[k] == helium[k] || out[k] == other[k], "arm_cmplx_mult_cmplx_f32 fuses one product");
    }
#endif
}

static void filtering(void)
{
    const float32_t coeffs[3] = {0.25f, 0.5f, 0.25f};
    float32_t state[3 + 4 - 1];
    const float32_t in[4] = {4.0f, 0.0f, 0.0f, 8.0f};
    const float32_t expected[4] = {1.0f, 2.0f, 1.0f, 2.0f};
    float32_t out[4];
    arm_fir_instance_f32 fir;
    arm_fir_init_f32(&fir, 3, coeffs, state, 4);
    arm_fir_f32(&fir, in, out, 4);
    expect(memcmp(out, expected, sizeof out) == 0, "arm_fir_f32");
}

static void transform(void)
{
    float32_t in[32] = {0};
    float32_t out[32];
    arm_rfft_fast_instance_f32 rfft;
    in[0] = 1.0f;
    if (arm_rfft_fast_init_f32(&rfft, 32) != ARM_MATH_SUCCESS) {
        expect(0, "arm_rfft_fast_init_f32 status");
        return;
    }
    arm_rfft_fast_f32(&rfft, in, out, 0);
    /* An impulse has a flat spectrum: every bin is 1 + 0i, DC and Nyquist packed into out[0], out[1]. */
    int flat = 1;
    for (int k = 0; k < 32; k++) {
        flat &= out[k] == ((k % 2 == 0 || k == 1) ? 1.0f : 0.0f);
    }
    expect(flat, "arm_rfft_fast_f32 impulse");
}

int main(void)
{
    basic_math();
    matrix();
    fixed_transform();
    complex_math();
    filtering();
    transform();
    printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
