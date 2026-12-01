#include "Test.h"
#include "Pattern.h"

#include "dsp/support_functions.h"
#include "dsp/support_functions_f16.h"

class SupportExactF16:public Client::Suite
    {
        public:
            SupportExactF16(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "SupportExactF16_decl.h"

            Client::Pattern<float16_t> inputs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<q15_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<q15_t> ref;

            int rounding;
    };
