#include "MatInit.h"
#include <stdio.h>
#include "Error.h"
#include "MatInitCheck.h"

    void MatInit::test_mat_init_f64()
    {
        MatInitCheck::check<arm_matrix_instance_f64, float64_t>(arm_mat_init_f64);
    }

    void MatInit::test_mat_init_f32()
    {
        MatInitCheck::check<arm_matrix_instance_f32, float32_t>(arm_mat_init_f32);
    }

    void MatInit::test_mat_init_q31()
    {
        MatInitCheck::check<arm_matrix_instance_q31, q31_t>(arm_mat_init_q31);
    }

    void MatInit::test_mat_init_q15()
    {
        MatInitCheck::check<arm_matrix_instance_q15, q15_t>(arm_mat_init_q15);
    }

    void MatInit::test_mat_init_q7()
    {
        MatInitCheck::check<arm_matrix_instance_q7, q7_t>(arm_mat_init_q7);
    }

    void MatInit::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)params;
        (void)mgr;
    }

    void MatInit::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)mgr;
    }
