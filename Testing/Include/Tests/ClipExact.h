#include "Test.h"
#include "Pattern.h"

#include "dsp/basic_math_functions.h"

class ClipExact:public Client::Suite
    {
        public:
            ClipExact(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "ClipExact_decl.h"

            Client::Pattern<uint32_t> configs;

            Client::Pattern<q7_t> inputsQ7;
            Client::Pattern<q15_t> inputsQ15;
            Client::Pattern<q31_t> inputsQ31;
            Client::Pattern<float32_t> inputsF32;
            Client::Pattern<q7_t> boundsQ7;
            Client::Pattern<q15_t> boundsQ15;
            Client::Pattern<q31_t> boundsQ31;
            Client::Pattern<float32_t> boundsF32;

            Client::LocalPattern<q7_t> outputQ7;
            Client::LocalPattern<q15_t> outputQ15;
            Client::LocalPattern<q31_t> outputQ31;
            Client::LocalPattern<float32_t> outputF32;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<q7_t> refQ7;
            Client::RefPattern<q15_t> refQ15;
            Client::RefPattern<q31_t> refQ31;
            Client::RefPattern<float32_t> refF32;
    };
