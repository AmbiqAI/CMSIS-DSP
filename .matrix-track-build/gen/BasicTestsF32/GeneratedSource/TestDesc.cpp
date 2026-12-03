#include "Test.h"

#include "BasicTestsF32.h"
    BasicTestsF32::BasicTestsF32(Testing::testID_t id):Client::Suite(id)
    {
        this->addTest(1,(Client::test)&BasicTestsF32::test_add_f32);
this->addTest(2,(Client::test)&BasicTestsF32::test_add_f32);
this->addTest(3,(Client::test)&BasicTestsF32::test_add_f32);
this->addTest(4,(Client::test)&BasicTestsF32::test_sub_f32);
this->addTest(5,(Client::test)&BasicTestsF32::test_sub_f32);
this->addTest(6,(Client::test)&BasicTestsF32::test_sub_f32);
this->addTest(7,(Client::test)&BasicTestsF32::test_mult_f32);
this->addTest(8,(Client::test)&BasicTestsF32::test_mult_f32);
this->addTest(9,(Client::test)&BasicTestsF32::test_mult_f32);
this->addTest(10,(Client::test)&BasicTestsF32::test_negate_f32);
this->addTest(11,(Client::test)&BasicTestsF32::test_negate_f32);
this->addTest(12,(Client::test)&BasicTestsF32::test_negate_f32);
this->addTest(13,(Client::test)&BasicTestsF32::test_offset_f32);
this->addTest(14,(Client::test)&BasicTestsF32::test_offset_f32);
this->addTest(15,(Client::test)&BasicTestsF32::test_offset_f32);
this->addTest(16,(Client::test)&BasicTestsF32::test_scale_f32);
this->addTest(17,(Client::test)&BasicTestsF32::test_scale_f32);
this->addTest(18,(Client::test)&BasicTestsF32::test_scale_f32);
this->addTest(19,(Client::test)&BasicTestsF32::test_dot_prod_f32);
this->addTest(20,(Client::test)&BasicTestsF32::test_dot_prod_f32);
this->addTest(21,(Client::test)&BasicTestsF32::test_dot_prod_f32);
this->addTest(22,(Client::test)&BasicTestsF32::test_abs_f32);
this->addTest(23,(Client::test)&BasicTestsF32::test_abs_f32);
this->addTest(24,(Client::test)&BasicTestsF32::test_abs_f32);
this->addTest(25,(Client::test)&BasicTestsF32::test_add_f32);
this->addTest(26,(Client::test)&BasicTestsF32::test_sub_f32);
this->addTest(27,(Client::test)&BasicTestsF32::test_mult_f32);
this->addTest(28,(Client::test)&BasicTestsF32::test_negate_f32);
this->addTest(29,(Client::test)&BasicTestsF32::test_offset_f32);
this->addTest(30,(Client::test)&BasicTestsF32::test_scale_f32);
this->addTest(31,(Client::test)&BasicTestsF32::test_dot_prod_f32);
this->addTest(32,(Client::test)&BasicTestsF32::test_abs_f32);
this->addTest(33,(Client::test)&BasicTestsF32::test_clip_f32);
this->addTest(34,(Client::test)&BasicTestsF32::test_clip_f32);
this->addTest(35,(Client::test)&BasicTestsF32::test_clip_f32);

    }
