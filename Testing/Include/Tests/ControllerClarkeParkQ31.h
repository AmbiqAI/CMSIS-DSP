#include "Test.h"
#include "Pattern.h"

#include "dsp/controller_functions.h"

class ControllerClarkeParkQ31:public Client::Suite
    {
        public:
            ControllerClarkeParkQ31(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "ControllerClarkeParkQ31_decl.h"

            // (Ia, Ib) or (Ialpha, Ibeta) per case, and (Ialpha, Ibeta, sin, cos) or (Id, Iq, sin, cos)
            Client::Pattern<q31_t> pairs;
            Client::Pattern<q31_t> quads;
            Client::Pattern<uint32_t> bound;

            Client::LocalPattern<q31_t> output;
            // Loaded in dump mode too: each output is checked against it and the output is sized from it
            Client::Pattern<q31_t> ref;
    };
