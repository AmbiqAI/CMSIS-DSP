#include "SVMExactF32.h"
#include <stdio.h>
#include <string.h>
#include "Error.h"

/*
 * Ambiq: the linear, polynomial, rbf and sigmoid SVM predictions at each number of support vectors from 0 to 9
 * (AMBIQ_PATCHES.md #TBD). PatternGeneration/SVMExact.py takes the cases and their classes from the model of
 * Regression/run_mve_svm_predict_exact.py, which runs the same kernels on Corstone-300 against MPU guards: the
 * inputs are chosen so that the class does not depend on the order of the sums or on the accuracy of exp and
 * tanh, so the references hold on every variant.
 *
 * A configuration row is a call: (support vectors, dimension, offset of its inputs, twice the intercept, the
 * support vector that alone has a coefficient or -1, that coefficient, gamma, coef0, degree). The inputs of a
 * call are its input vector, the dual coefficients of a dense call and the support vectors. In a call with a
 * lone coefficient the class is wrong when that support vector's kernel value is weighted with another
 * coefficient: the Helium sigmoid kernels gave the last of 4n + 3 support vectors the coefficient of the vector
 * two before it.
 *
 * The three arrays are copied in front of PAD elements of NaN, which no class may depend on, and the words
 * around the result must keep their canary.
 */

#define MAX_COUNT 9
#define MAX_DIM 17
#define PAD 8
#define ROW 9U
#define CANARY 0x5A5A5A5A

static float32_t dualBuf[MAX_COUNT + PAD];
static float32_t svBuf[MAX_COUNT * MAX_DIM + PAD];
static float32_t inBuf[MAX_DIM + PAD];
static const int32_t classes[2] = {11, 22};

/* Copies n elements in front of PAD elements of NaN. */
static void place(float32_t *buf, const float32_t *src, int32_t n)
{
    const uint32_t nan = 0x7FC00000U;

    memcpy(buf, src, (size_t)n * sizeof(float32_t));
    for (int32_t i = n; i < n + PAD; i++)
    {
        memcpy(&buf[i], &nan, sizeof(nan));
    }
}

    /* predict makes one call. Each test names its kernel itself, which is how Testing/coverage/inventory.py
       maps a kernel to this suite. */
    void SVMExactF32::cases(Predict predict)
    {
        const int16_t *cfg = configs.ptr();
        const float32_t *pool = inputs.ptr();
        int32_t *out = output.ptr();
        const unsigned long nbRows = configs.nbSamples() / ROW;
        const long nbInputs = (long)inputs.nbSamples();

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % ROW == 0 && output.nbSamples() == nbRows);
        for (unsigned long r = 0; r < nbRows; r++, cfg += ROW)
        {
            const int32_t count = cfg[0], dim = cfg[1], offset = cfg[2], hot = cfg[4];
            int32_t result[3] = {CANARY, 0, CANARY};
            Call call;

            ASSERT_TRUE(count >= 0 && count <= MAX_COUNT && dim >= 1 && dim <= MAX_DIM && hot >= -1 && hot < count);
            ASSERT_TRUE(offset >= 0 && offset <= nbInputs && dim + count + count * dim <= nbInputs - offset);
            place(inBuf, &pool[offset], dim);
            place(dualBuf, &pool[offset + dim], count);
            if (hot >= 0)
            {
                for (int32_t i = 0; i < count; i++)
                {
                    dualBuf[i] = (float32_t)(i == hot ? cfg[5] : 0);
                }
            }
            place(svBuf, &pool[offset + dim + count], count * dim);
            call.count = (uint32_t)count;
            call.dim = (uint32_t)dim;
            call.intercept = (float32_t)(0.5f * (float32_t)cfg[3]);
            call.gamma = (float32_t)cfg[6];
            call.coef0 = (float32_t)cfg[7];
            call.degree = cfg[8];
            call.dual = dualBuf;
            call.sv = svBuf;
            call.in = inBuf;

            predict(call, &result[1]);

            ASSERT_TRUE(result[0] == CANARY && result[2] == CANARY);
            out[r] = result[1];
        }
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(ref, output);
    }

    void SVMExactF32::test_svm_linear_exact_f32()
    {
        cases([](const Call &c, int32_t *result)
        {
            arm_svm_linear_instance_f32 S;
            arm_svm_linear_init_f32(&S, c.count, c.dim, c.intercept, c.dual, c.sv, classes);
            arm_svm_linear_predict_f32(&S, c.in, result);
        });
    }

    void SVMExactF32::test_svm_polynomial_exact_f32()
    {
        cases([](const Call &c, int32_t *result)
        {
            arm_svm_polynomial_instance_f32 S;
            arm_svm_polynomial_init_f32(&S, c.count, c.dim, c.intercept, c.dual, c.sv, classes, c.degree, c.coef0,
                                        c.gamma);
            arm_svm_polynomial_predict_f32(&S, c.in, result);
        });
    }

    void SVMExactF32::test_svm_rbf_exact_f32()
    {
        cases([](const Call &c, int32_t *result)
        {
            arm_svm_rbf_instance_f32 S;
            arm_svm_rbf_init_f32(&S, c.count, c.dim, c.intercept, c.dual, c.sv, classes, c.gamma);
            arm_svm_rbf_predict_f32(&S, c.in, result);
        });
    }

    void SVMExactF32::test_svm_sigmoid_exact_f32()
    {
        cases([](const Call &c, int32_t *result)
        {
            arm_svm_sigmoid_instance_f32 S;
            arm_svm_sigmoid_init_f32(&S, c.count, c.dim, c.intercept, c.dual, c.sv, classes, c.coef0, c.gamma);
            arm_svm_sigmoid_predict_f32(&S, c.in, result);
        });
    }

    void SVMExactF32::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)params;
       switch(id)
       {
        case SVMExactF32::TEST_SVM_LINEAR_EXACT_F32_1:
          inputs.reload(SVMExactF32::INPUTSLINEAR_F32_ID,mgr);
          configs.reload(SVMExactF32::CONFIGSLINEAR_S16_ID,mgr);
          ref.reload(SVMExactF32::REFSLINEAR_S32_ID,mgr);
        break;
        case SVMExactF32::TEST_SVM_POLYNOMIAL_EXACT_F32_2:
          inputs.reload(SVMExactF32::INPUTSPOLY_F32_ID,mgr);
          configs.reload(SVMExactF32::CONFIGSPOLY_S16_ID,mgr);
          ref.reload(SVMExactF32::REFSPOLY_S32_ID,mgr);
        break;
        case SVMExactF32::TEST_SVM_RBF_EXACT_F32_3:
          inputs.reload(SVMExactF32::INPUTSRBF_F32_ID,mgr);
          configs.reload(SVMExactF32::CONFIGSRBF_S16_ID,mgr);
          ref.reload(SVMExactF32::REFSRBF_S32_ID,mgr);
        break;
        default:
          inputs.reload(SVMExactF32::INPUTSSIGMOID_F32_ID,mgr);
          configs.reload(SVMExactF32::CONFIGSSIGMOID_S16_ID,mgr);
          ref.reload(SVMExactF32::REFSSIGMOID_S32_ID,mgr);
        break;
       }
       output.create(ref.nbSamples(),SVMExactF32::OUT_S32_ID,mgr);
    }

    void SVMExactF32::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
