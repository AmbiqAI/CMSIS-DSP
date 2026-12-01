#include "Test.h"
#include "Pattern.h"

#include "dsp/fast_math_functions_f16.h"

class FastMathClassF16:public Client::Suite
    {
        public:
            FastMathClassF16(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "FastMathClassF16_decl.h"

            Client::Pattern<float16_t> inputs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<float16_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<float16_t> ref;
    };
