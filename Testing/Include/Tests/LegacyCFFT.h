#ifndef LEGACY_CFFT_H
#define LEGACY_CFFT_H

#include "Test.h"
#include "Pattern.h"
#include "dsp/transform_functions.h"
#include "LegacyCFFTRunner.h"

class LegacyCFFT : public Client::Suite
{
public:
    LegacyCFFT(Testing::testID_t id);
    virtual void setUp(Testing::testID_t, std::vector<Testing::param_t>&, Client::PatternMgr *);
    virtual void tearDown(Testing::testID_t, Client::PatternMgr *);

private:
    #include "LegacyCFFT_decl.h"
    Client::Pattern<float32_t> inputF32;
    Client::Pattern<q15_t> inputQ15;
    Client::Pattern<q31_t> inputQ31;
    Client::Pattern<uint32_t> sizes;
    Client::Pattern<float32_t> refF32;
    Client::Pattern<q15_t> refQ15;
    Client::Pattern<q31_t> refQ31;
    Client::Pattern<q15_t> expectedRadix2Q15Flag0;
    Client::Pattern<q31_t> expectedRadix2Q31Flag0;
    Client::LocalPattern<float32_t> outputF32;
    Client::LocalPattern<q15_t> outputQ15;
    Client::LocalPattern<q31_t> outputQ31;
    uint8_t inverse;
    uint8_t bitReverse;
};

#endif
