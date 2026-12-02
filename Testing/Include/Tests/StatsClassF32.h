#include "Test.h"
#include "Pattern.h"

#include "dsp/statistics_functions.h"

class StatsClassF32:public Client::Suite
    {
        public:
            StatsClassF32(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "StatsClassF32_decl.h"

            Client::Pattern<float32_t> baseA;
            Client::Pattern<float32_t> baseB;
            Client::Pattern<float32_t> pairs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<float32_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<float32_t> ref;
    };
