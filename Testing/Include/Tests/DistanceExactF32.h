#include "Test.h"
#include "Pattern.h"

#include "dsp/distance_functions.h"

class DistanceExactF32:public Client::Suite
    {
        public:
            DistanceExactF32(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "DistanceExactF32_decl.h"

            Client::Pattern<uint32_t> sizes;
            Client::Pattern<float32_t> inputA;
            Client::Pattern<float32_t> inputB;
            Client::Pattern<float64_t> inputA64;
            Client::Pattern<float64_t> inputB64;

            Client::LocalPattern<float32_t> output;
            Client::LocalPattern<float64_t> output64;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<float32_t> ref;
            Client::RefPattern<float64_t> ref64;
    };
