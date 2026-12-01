#include "Test.h"
#include "Pattern.h"

#include "dsp/transform_functions.h"

class TransformBufferSizes:public Client::Suite
    {
        public:
            TransformBufferSizes(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "TransformBufferSizes_decl.h"

            void mfccTmpF32(bool nyquist);
    };
