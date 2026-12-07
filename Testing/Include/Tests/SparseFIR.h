#include "Test.h"
#include "Pattern.h"

#include "dsp/filtering_functions.h"

class SparseFIR: public Client::Suite
{
public:
    SparseFIR(Testing::testID_t id);
    virtual void setUp(Testing::testID_t, std::vector<Testing::param_t>& params, Client::PatternMgr *mgr);
    virtual void tearDown(Testing::testID_t, Client::PatternMgr *mgr);

private:
    #include "SparseFIR_decl.h"

    Client::Pattern<uint32_t> configs;
    Client::Pattern<int32_t> delays;
    Client::Pattern<float32_t> inputsF32;
    Client::Pattern<float32_t> coefsF32;
    Client::Pattern<float32_t> refF32;
    Client::Pattern<float32_t> oneTapRefF32;
    Client::LocalPattern<float32_t> outputF32;
    Client::Pattern<q31_t> inputsQ31;
    Client::Pattern<q31_t> coefsQ31;
    Client::Pattern<q31_t> refQ31;
    Client::Pattern<q31_t> oneTapRefQ31;
    Client::LocalPattern<q31_t> outputQ31;
    Client::Pattern<q15_t> inputsQ15;
    Client::Pattern<q15_t> coefsQ15;
    Client::Pattern<q15_t> refQ15;
    Client::Pattern<q15_t> oneTapRefQ15;
    Client::LocalPattern<q15_t> outputQ15;
    Client::Pattern<q7_t> inputsQ7;
    Client::Pattern<q7_t> coefsQ7;
    Client::Pattern<q7_t> refQ7;
    Client::Pattern<q7_t> oneTapRefQ7;
    Client::LocalPattern<q7_t> outputQ7;
};
