#include "Test.h"

#include "MatrixTrackGF16.h"
    MatrixTrackGF16::MatrixTrackGF16(Testing::testID_t id):Client::Suite(id)
    {
        this->addTest(1,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(2,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(3,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(4,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(5,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(6,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(7,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(8,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(9,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(10,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(11,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(12,(Client::test)&MatrixTrackGF16::test_matrix_f16);
this->addTest(13,(Client::test)&MatrixTrackGF16::test_matrix_errors_f16);

    }
