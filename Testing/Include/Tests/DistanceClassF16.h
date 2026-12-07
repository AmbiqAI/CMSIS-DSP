#include "Test.h"
#include "Pattern.h"

#include "dsp/distance_functions_f16.h"

class DistanceClassF16:public Client::Suite
    {
        public:
            DistanceClassF16(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "DistanceClassF16_decl.h"

            Client::Pattern<float16_t> baseA;
            Client::Pattern<float16_t> baseB;
            Client::Pattern<float16_t> pairs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<float16_t> output;
            // Loaded in dump mode too: each row is checked against it and the output is sized from it
            Client::Pattern<float16_t> ref;
    };
