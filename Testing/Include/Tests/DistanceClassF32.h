#include "Test.h"
#include "Pattern.h"

#include "dsp/distance_functions.h"

class DistanceClassF32:public Client::Suite
    {
        public:
            DistanceClassF32(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "DistanceClassF32_decl.h"

            Client::Pattern<float32_t> baseA;
            Client::Pattern<float32_t> baseB;
            Client::Pattern<float32_t> pairs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<float32_t> output;
            // Loaded in dump mode too: each row is checked against it and the output is sized from it
            Client::Pattern<float32_t> ref;
    };
