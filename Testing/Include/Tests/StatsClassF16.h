#include "Test.h"
#include "Pattern.h"

#include "dsp/statistics_functions_f16.h"

class StatsClassF16:public Client::Suite
    {
        public:
            StatsClassF16(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "StatsClassF16_decl.h"

            Client::Pattern<float16_t> baseA;
            Client::Pattern<float16_t> baseB;
            Client::Pattern<float16_t> pairs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<float16_t> output;
            // Loaded in dump mode too: each row is checked against it and the output is sized from it
            Client::Pattern<float16_t> ref;
    };
