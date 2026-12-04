#include "Test.h"
#include "Pattern.h"
#include "dsp/matrix_functions_f16.h"

class MatrixTrackGF16 : public Client::Suite
{
public:
    MatrixTrackGF16(Testing::testID_t id);
    void setUp(Testing::testID_t id, std::vector<Testing::param_t>& params, Client::PatternMgr *mgr);
    void tearDown(Testing::testID_t id, Client::PatternMgr *mgr);
private:
    #include "MatrixTrackGF16_decl.h"
    Client::Pattern<uint32_t> configs;
    Client::Pattern<float16_t> inputsA, inputsB;
    Client::Pattern<float64_t> refs;
    Client::LocalPattern<float16_t> output;
    unsigned operation;
};
