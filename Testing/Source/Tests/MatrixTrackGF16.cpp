#include "MatrixTrackGF16.h"
#include "Error.h"
#include <cmath>
#include <cstring>

namespace {
constexpr unsigned CAP = 256, PAD = 16;
constexpr uint16_t CANARY = 0x5a5a;
float16_t a[CAP + PAD], b[CAP + PAD], out[CAP + PAD], q[CAP + PAD];
float16_t tau[CAP + PAD], tmpa[CAP + PAD], tmpb[CAP + PAD];

uint16_t bits(const float16_t *p)
{
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

void guard(float16_t *p, unsigned n)
{
    for (unsigned i = n; i < n + PAD; ++i)
        memcpy(p + i, &CANARY, sizeof(CANARY));
}

void check_guard(const float16_t *p, unsigned n)
{
    for (unsigned i = n; i < n + PAD; ++i)
        ASSERT_TRUE(bits(p + i) == CANARY);
}

void check(const float16_t *p, const float64_t *ref, unsigned n, double bound)
{
    for (unsigned i = 0; i < n; ++i)
    {
        // A bit test still rejects infinities and NaNs under -ffast-math.
        ASSERT_TRUE((bits(p + i) & 0x7c00U) != 0x7c00U);
        ASSERT_TRUE(std::fabs((double)p[i] - ref[i]) <= bound);
    }
}
}

void MatrixTrackGF16::test_matrix_f16()
{
    const uint32_t *cfg = configs.ptr();
    unsigned outputPos = 0;
    ASSERT_TRUE(configs.nbSamples() % 7 == 0 && configs.nbSamples() != 0);
    for (unsigned c = 0; c < configs.nbSamples() / 7; ++c, cfg += 7)
    {
        const unsigned op = cfg[0], m = cfg[1], n = cfg[2], k = cfg[3];
        if (op != operation) continue;
        const unsigned na = op == 4 ? 2*m*n : op == 5 ? m*k :
                            op == 6 || op == 7 ? m*m :
                            op == 8 || op == 9 ? m*m :
                            op == 10 ? m : m*n;
        const unsigned nb = op <= 1 ? m*n : op == 5 ? k*n : op == 8 || op == 9 ? m*n : 0;
        const unsigned nr = op == 4 ? 2*m*n : op == 6 || op == 7 ? m*m :
                            op == 10 ? m+1 : op == 11 ? m*n+(k ? 0 : m*m)+n : m*n;
        ASSERT_TRUE(op <= 11 && m >= 1 && m <= 9 && n >= 1 && n <= 9 && k <= 9);
        ASSERT_TRUE(na <= CAP && nb <= CAP && nr <= CAP);
        ASSERT_TRUE(cfg[4] <= inputsA.nbSamples() && na <= inputsA.nbSamples() - cfg[4]);
        ASSERT_TRUE(cfg[5] <= inputsB.nbSamples() && nb <= inputsB.nbSamples() - cfg[5]);
        ASSERT_TRUE(cfg[6] <= refs.nbSamples() && nr <= refs.nbSamples() - cfg[6]);
        memcpy(a, inputsA.ptr() + cfg[4], na*sizeof(float16_t));
        if (nb) memcpy(b, inputsB.ptr() + cfg[5], nb*sizeof(float16_t));
        memset(out, 0, CAP*sizeof(float16_t));
        memset(q, 0, CAP*sizeof(float16_t));
        memset(tau, 0, CAP*sizeof(float16_t));
        memset(tmpa, 0, CAP*sizeof(float16_t));
        memset(tmpb, 0, CAP*sizeof(float16_t));
        guard(out, op == 4 ? 2*m*n : op == 10 ? m : op == 11 ? m*n : nr);
        const float64_t *ref = refs.ptr() + cfg[6];
        arm_matrix_instance_f16 ma = {(uint16_t)m, (uint16_t)n, a};
        arm_matrix_instance_f16 mb = {(uint16_t)m, (uint16_t)n, b};
        arm_matrix_instance_f16 md = {(uint16_t)m, (uint16_t)n, out};
        arm_status status = ARM_MATH_SUCCESS;
        switch (op)
        {
        case 0: status = arm_mat_add_f16(&ma, &mb, &md); break;
        case 1: status = arm_mat_sub_f16(&ma, &mb, &md); break;
        case 2: status = arm_mat_scale_f16(&ma, (float16_t)0.75f, &md); break;
        case 3:
            md.numRows = n; md.numCols = m;
            status = arm_mat_trans_f16(&ma, &md); break;
        case 4:
            md.numRows = n; md.numCols = m;
            status = arm_mat_cmplx_trans_f16(&ma, &md); break;
        case 5:
            ma.numCols = k; mb.numRows = k;
            status = arm_mat_mult_f16(&ma, &mb, &md); break;
        case 6: status = arm_mat_inverse_f16(&ma, &md); break;
        case 7: status = arm_mat_cholesky_f16(&ma, &md); break;
        case 8:
            ma.numCols = m;
            status = arm_mat_solve_lower_triangular_f16(&ma, &mb, &md); break;
        case 9:
            ma.numCols = m;
            status = arm_mat_solve_upper_triangular_f16(&ma, &mb, &md); break;
        case 10:
            tau[0] = arm_householder_f16(a, (float16_t)0, m, out);
            break;
        case 11:
        {
            arm_matrix_instance_f16 mq = {(uint16_t)m, (uint16_t)m, q};
            guard(q, m*m);
            guard(tau, n);
            guard(tmpa, m);
            guard(tmpb, m);
            status = arm_mat_qr_f16(&ma, (float16_t)0, &md, k ? nullptr : &mq, tau, tmpa, tmpb);
            break;
        }
        }
        ASSERT_TRUE(status == ARM_MATH_SUCCESS);
        // Add/subtract and scale use quarters and sixteenths of magnitude
        // at most 4. Transposes only copy. Multiplication accumulates at most
        // nine sixteenths with magnitude at most 36; all are exact in binary16.
        // Inverse and triangular solves use a bidiagonal matrix with diagonal
        // 2, off-diagonal +/-1/2 and blocks of at most four rows; their dyadic
        // intermediates are exactly representable. Cholesky reconstructs that
        // same matrix (diagonal 2, off-diagonal +/-1/2) exactly. Thus each
        // of these operations has zero error for these particular inputs.
        //
        // For 10-11 the only nontrivial reflector is [+-3,4,0,...].
        // The norm 5, the reciprocal 1/8 and the reflector v (1, +-1/2, 0...)
        // are exact. tau=8/5 incurs <=u relative error, u=2^-11, hence
        // absolute error <=2u, and so does tau*v. An update subtracts
        // tau*v*w, w=v^T A exact. For R, |w|<=5, the product is about 8 and
        // the result at most 5: 5*2u + 8u + 4u = 22u. For Q, |w|<=1, the
        // product is exact and the result below 1: 2u + u/2 < 3u. Separate
        // products and adds are included; a fused operation rounds once less.
        constexpr double u = 1.0 / 2048.0;
        if (op < 10) check(out, ref, nr, 0.0);
        else if (op == 10)
        {
            check(out, ref, m, 0.0);
            check(tau, ref + m, 1, 2*u);
        }
        else
        {
            check(out, ref, m*n, 22*u);
            if (!k) check(q, ref + m*n, m*m, 3*u);
            check(tau, ref + m*n + (k ? 0 : m*m), n, 2*u);
            check_guard(q, m*m);
            check_guard(tau, n);
            check_guard(tmpa, m);
            check_guard(tmpb, m);
        }
        check_guard(out, op == 4 ? 2*m*n : op == 10 ? m : op == 11 ? m*n : nr);
        const unsigned nout = op == 4 ? 2*m*n : op == 10 ? m : op == 11 ? m*n : nr;
        ASSERT_TRUE(outputPos <= output.nbSamples() && nout <= output.nbSamples() - outputPos);
        memcpy(output.ptr() + outputPos, out, nout * sizeof(float16_t));
        outputPos += nout;
    }
    ASSERT_TRUE(outputPos <= output.nbSamples());
    ASSERT_EMPTY_TAIL(output);
}

void MatrixTrackGF16::test_matrix_errors_f16()
{
    memset(a, 0, sizeof(a));
    memset(b, 0, sizeof(b));
    memset(out, 0, sizeof(out));
    arm_matrix_instance_f16 ma = {2, 2, a}, mb = {2, 1, b}, md = {2, 1, out};
    ASSERT_TRUE(arm_mat_solve_lower_triangular_f16(&ma, &mb, &md) == ARM_MATH_SINGULAR);
    ASSERT_TRUE(arm_mat_solve_upper_triangular_f16(&ma, &mb, &md) == ARM_MATH_SINGULAR);
    md.numCols = 2;
    ASSERT_TRUE(arm_mat_inverse_f16(&ma, &md) == ARM_MATH_SINGULAR);
    ASSERT_TRUE(arm_mat_cholesky_f16(&ma, &md) == ARM_MATH_DECOMPOSITION_FAILURE);
    ma.numRows = 1;
    ASSERT_TRUE(arm_mat_qr_f16(&ma, 0, &md, nullptr, tau, tmpa, tmpb) == ARM_MATH_SIZE_MISMATCH);
#if defined(ARM_MATH_MATRIX_CHECK)
    ma.numRows = 2;
    md.numRows = 1;
    ASSERT_TRUE(arm_mat_add_f16(&ma, &ma, &md) == ARM_MATH_SIZE_MISMATCH);
    ASSERT_TRUE(arm_mat_sub_f16(&ma, &ma, &md) == ARM_MATH_SIZE_MISMATCH);
    ASSERT_TRUE(arm_mat_scale_f16(&ma, 1, &md) == ARM_MATH_SIZE_MISMATCH);
    ASSERT_TRUE(arm_mat_trans_f16(&ma, &md) == ARM_MATH_SIZE_MISMATCH);
    ASSERT_TRUE(arm_mat_cmplx_trans_f16(&ma, &md) == ARM_MATH_SIZE_MISMATCH);
    ASSERT_TRUE(arm_mat_mult_f16(&ma, &ma, &md) == ARM_MATH_SIZE_MISMATCH);
    ASSERT_TRUE(arm_mat_inverse_f16(&ma, &md) == ARM_MATH_SIZE_MISMATCH);
    ASSERT_TRUE(arm_mat_cholesky_f16(&ma, &md) == ARM_MATH_SIZE_MISMATCH);
    mb.numRows = 1;
    ASSERT_TRUE(arm_mat_solve_lower_triangular_f16(&ma, &mb, &md) == ARM_MATH_SIZE_MISMATCH);
    ASSERT_TRUE(arm_mat_solve_upper_triangular_f16(&ma, &mb, &md) == ARM_MATH_SIZE_MISMATCH);
#endif
}

// Q is m x m and tau has n elements (arm_mat_qr_f16's documentation), so Q must not depend on tau[n] when m > n.
void MatrixTrackGF16::test_arm_mat_qr_f16_defect_1()
{
    const float64_t expected[] = {-0.6, -0.8, -0.8, 0.6};
    memset(out, 0, sizeof(out));
    memset(q, 0, sizeof(q));
    memset(tau, 0, sizeof(tau));
    a[0] = 3; a[1] = 4;
    tau[1] = 1; // Sentinel beyond the documented one-element tau.
    arm_matrix_instance_f16 ma = {2, 1, a}, mr = {2, 1, out}, mq = {2, 2, q};
    ASSERT_TRUE(arm_mat_qr_f16(&ma, 0, &mr, &mq, tau, tmpa, tmpb) == ARM_MATH_SUCCESS);
    check(q, expected, 4, 3.0 / 2048.0); // The bound of Q in test_matrix_f16.
}

void MatrixTrackGF16::setUp(Testing::testID_t id, std::vector<Testing::param_t>&, Client::PatternMgr *mgr)
{
    operation = id - 1;
    configs.reload(CONFIGS_U32_ID, mgr);
    inputsA.reload(INPUTSA_F16_ID, mgr);
    inputsB.reload(INPUTSB_F16_ID, mgr);
    refs.reload(REFS_F64_ID, mgr);
    output.create(refs.nbSamples(), OUT_F16_ID, mgr);
}

void MatrixTrackGF16::tearDown(Testing::testID_t, Client::PatternMgr *mgr) { output.dump(mgr); }
