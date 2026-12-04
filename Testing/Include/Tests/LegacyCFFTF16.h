#ifndef LEGACY_CFFT_F16_H
#define LEGACY_CFFT_F16_H

#include "Test.h"
#include "Pattern.h"
#include "dsp/transform_functions_f16.h"
#include "LegacyCFFTRunner.h"

class LegacyCFFTF16 : public Client::Suite
{
public:
    LegacyCFFTF16(Testing::testID_t id);
    virtual void setUp(Testing::testID_t, std::vector<Testing::param_t>&, Client::PatternMgr *);
    virtual void tearDown(Testing::testID_t, Client::PatternMgr *);

private:
    #include "LegacyCFFTF16_decl.h"
    Client::Pattern<float16_t> inputF16;
    Client::Pattern<uint32_t> sizes;
    Client::Pattern<float16_t> refF16;
    Client::LocalPattern<float16_t> outputF16;
    uint8_t inverse;
    uint8_t bitReverse;
};

#endif
