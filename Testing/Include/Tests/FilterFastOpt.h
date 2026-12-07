#include "Test.h"
#include "Pattern.h"

#include "dsp/filtering_functions.h"

class FilterFastOpt: public Client::Suite
{
public:
    FilterFastOpt(Testing::testID_t id);
    virtual void setUp(Testing::testID_t, std::vector<Testing::param_t>& params, Client::PatternMgr *mgr);
    virtual void tearDown(Testing::testID_t, Client::PatternMgr *mgr);

private:
    #include "FilterFastOpt_decl.h"

    Client::Pattern<q15_t> inputsQ15;
    Client::Pattern<q31_t> inputsQ31;
    Client::Pattern<q7_t> inputsQ7;
    Client::Pattern<q15_t> coefsQ15;
    Client::Pattern<q31_t> coefsQ31;
    Client::Pattern<q15_t> biquadCoefsQ15;
    Client::Pattern<q31_t> biquadCoefsQ31;
    Client::Pattern<uint32_t> pairs;

    Client::Pattern<q15_t> convFastQ15Refs;
    Client::Pattern<q15_t> convFastOptQ15Refs;
    Client::Pattern<q15_t> convOptQ15Refs;
    Client::Pattern<q31_t> convFastQ31Refs;
    Client::Pattern<q7_t> convOptQ7Refs;
    Client::Pattern<q15_t> correlateFastQ15Refs;
    Client::Pattern<q15_t> correlateFastOptQ15Refs;
    Client::Pattern<q15_t> correlateOptQ15Refs;
    Client::Pattern<q31_t> correlateFastQ31Refs;
    Client::Pattern<q7_t> correlateOptQ7Refs;
    Client::Pattern<q15_t> firFastQ15Refs;
    Client::Pattern<q31_t> firFastQ31Refs;
    Client::Pattern<q15_t> decimateFastQ15Refs;
    Client::Pattern<q31_t> decimateFastQ31Refs;
    Client::Pattern<q15_t> biquadFastQ15Refs;
    Client::Pattern<q31_t> biquadFastQ31Refs;
    Client::Pattern<q15_t> inputsExactQ15;
    Client::Pattern<q15_t> convQ15Refs;
    Client::Pattern<q15_t> correlateQ15Refs;
    Client::Pattern<q15_t> convPartialQ15Refs;

    Client::LocalPattern<q15_t> outputQ15;
    Client::LocalPattern<q31_t> outputQ31;
    Client::LocalPattern<q7_t> outputQ7;
    Client::PatternMgr *manager;
};
