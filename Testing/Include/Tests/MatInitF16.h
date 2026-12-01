#include "Test.h"
#include "Pattern.h"

#include "dsp/matrix_functions_f16.h"

class MatInitF16:public Client::Suite
    {
        public:
            MatInitF16(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "MatInitF16_decl.h"
    };
