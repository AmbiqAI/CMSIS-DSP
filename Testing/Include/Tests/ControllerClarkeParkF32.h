#include "Test.h"
#include "Pattern.h"

#include "dsp/controller_functions.h"

class ControllerClarkeParkF32:public Client::Suite
    {
        public:
            ControllerClarkeParkF32(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "ControllerClarkeParkF32_decl.h"

            // (Ia, Ib) or (Ialpha, Ibeta) per case, and (Ialpha, Ibeta, sin, cos) or (Id, Iq, sin, cos)
            Client::Pattern<float32_t> pairs;
            Client::Pattern<float32_t> quads;
            Client::Pattern<float64_t> bound;

            Client::LocalPattern<float32_t> output;
            // Loaded in dump mode too: each output is checked against it and the output is sized from it
            Client::Pattern<float64_t> ref;
    };
