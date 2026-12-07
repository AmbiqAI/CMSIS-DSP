#include "Test.h"
#include "Pattern.h"

#include "dsp/distance_functions_f16.h"

class DistanceExactF16:public Client::Suite
    {
        public:
            DistanceExactF16(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "DistanceExactF16_decl.h"

            Client::Pattern<uint32_t> sizes;
            Client::Pattern<float16_t> inputA;
            Client::Pattern<float16_t> inputB;

            Client::LocalPattern<float16_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<float16_t> ref;
    };
