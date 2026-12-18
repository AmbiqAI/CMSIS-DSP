#include "Test.h"
#include "Pattern.h"

#include "dsp/complex_math_functions.h"

class CmplxMagNaNF32:public Client::Suite
    {
        public:
            CmplxMagNaNF32(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "CmplxMagNaNF32_decl.h"
    };
