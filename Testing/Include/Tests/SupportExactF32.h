#include "Test.h"
#include "Pattern.h"

#include "dsp/support_functions.h"

class SupportExactF32:public Client::Suite
    {
        public:
            SupportExactF32(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "SupportExactF32_decl.h"

            Client::Pattern<float32_t> inputs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<q7_t> outputQ7;
            Client::LocalPattern<q15_t> outputQ15;
            Client::LocalPattern<q31_t> outputQ31;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<q7_t> refQ7;
            Client::RefPattern<q15_t> refQ15;
            Client::RefPattern<q31_t> refQ31;

            int rounding;
    };
