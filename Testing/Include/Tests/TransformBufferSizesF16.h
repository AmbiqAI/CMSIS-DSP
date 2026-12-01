#include "Test.h"
#include "Pattern.h"

#include "dsp/transform_functions.h"
#include "dsp/transform_functions_f16.h"

class TransformBufferSizesF16:public Client::Suite
    {
        public:
            TransformBufferSizesF16(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "TransformBufferSizesF16_decl.h"
    };
