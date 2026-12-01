#include "SortExactF32.h"
#include <stdio.h>
#include <string.h>
#include "Error.h"

/*
 * Ambiq: arm_sort_f32 with each of its six algorithms and arm_merge_sort_f32 at every blockSize from 0, in place
 * and out of place, in both directions (AMBIQ_PATCHES.md #135, #TBD). A sort only moves its inputs, so the
 * references of PatternGeneration/SortExactF32.py are exact on every variant. They come from the model of
 * Regression/run_spline_sort_bounds.py, which runs the same cases on Corstone-300 against MPU guards.
 *
 * A configuration row is (direction, in place, blockSize, input offset). The words around every buffer must keep
 * their canary, and arm_sort_f32 must not change its input in an out-of-place call.
 */

#define GUARD 8U
#define MAX_N 64U
#define LARGE_MAX 65536U
#define CANARY 4096.0f

static float32_t srcBuf[GUARD + MAX_N + GUARD];
static float32_t dstBuf[GUARD + MAX_N + GUARD];
static float32_t workBuf[GUARD + MAX_N + GUARD];
static float32_t largeBuf[LARGE_MAX];

static void fill(float32_t *p, uint32_t n, float32_t v)
{
    for (uint32_t i = 0; i < n; i++)
    {
        p[i] = v;
    }
}

/* Every word of a buffer outside its len elements still holds the canary. */
static void checkRest(const float32_t *buf, uint32_t len)
{
    for (uint32_t i = 0; i < GUARD + MAX_N + GUARD; i++)
    {
        ASSERT_TRUE((i >= GUARD && i < GUARD + len) || buf[i] == CANARY);
    }
}

    /* sort makes one call; keepsInput says that an out-of-place call must leave its input unchanged. Each test
       names its kernel itself, which is how Testing/coverage/inventory.py maps a kernel to this suite. */
    void SortExactF32::sortCases(SortCall sort, bool keepsInput)
    {
        const uint32_t *cfg = configs.ptr();
        const float32_t *x = inputs.ptr();
        const unsigned long nbRows = configs.nbSamples() / 4;
        float32_t *out = output.ptr();
        unsigned long pos = 0;

        ASSERT_TRUE(nbRows > 0 && configs.nbSamples() % 4 == 0);
        for (unsigned long r = 0; r < nbRows; r++, cfg += 4)
        {
            const uint32_t dir = cfg[0], inPlace = cfg[1], n = cfg[2], xo = cfg[3];
            float32_t *src = &srcBuf[GUARD];
            float32_t *dst = inPlace ? src : &dstBuf[GUARD];

            ASSERT_TRUE(dir <= 1U && inPlace <= 1U && n <= MAX_N);
            ASSERT_TRUE(xo <= inputs.nbSamples() && n <= inputs.nbSamples() - xo);
            fill(srcBuf, GUARD + MAX_N + GUARD, CANARY);
            fill(dstBuf, GUARD + MAX_N + GUARD, CANARY);
            fill(workBuf, GUARD + MAX_N + GUARD, CANARY);
            memcpy(src, &x[xo], n * sizeof(float32_t));

            sort(dir, src, dst, n);
            if (keepsInput && !inPlace)
            {
                ASSERT_TRUE(memcmp(src, &x[xo], n * sizeof(float32_t)) == 0);
            }

            checkRest(srcBuf, n);
            checkRest(workBuf, n);
            checkRest(dstBuf, inPlace ? 0U : n);

            ASSERT_TRUE(pos <= output.nbSamples() && n <= output.nbSamples() - pos);
            memcpy(&out[pos], dst, n * sizeof(float32_t));
            pos += n;
        }
        ASSERT_TRUE(pos == ref.nbSamples());
        ASSERT_EMPTY_TAIL(output);
        ASSERT_EQ(output, ref);
    }

    void SortExactF32::test_bitonic_sort_f32()
    {
        sortCases([](uint32_t dir, float32_t *src, float32_t *dst, uint32_t n)
        {
            arm_sort_instance_f32 S;

            arm_sort_init_f32(&S, ARM_SORT_BITONIC, (arm_sort_dir)dir);
            arm_sort_f32(&S, src, dst, n);
        }, true);
    }

    void SortExactF32::test_bubble_sort_f32()
    {
        sortCases([](uint32_t dir, float32_t *src, float32_t *dst, uint32_t n)
        {
            arm_sort_instance_f32 S;

            arm_sort_init_f32(&S, ARM_SORT_BUBBLE, (arm_sort_dir)dir);
            arm_sort_f32(&S, src, dst, n);
        }, true);
    }

    void SortExactF32::test_heap_sort_f32()
    {
        sortCases([](uint32_t dir, float32_t *src, float32_t *dst, uint32_t n)
        {
            arm_sort_instance_f32 S;

            arm_sort_init_f32(&S, ARM_SORT_HEAP, (arm_sort_dir)dir);
            arm_sort_f32(&S, src, dst, n);
        }, true);
    }

    void SortExactF32::test_insertion_sort_f32()
    {
        sortCases([](uint32_t dir, float32_t *src, float32_t *dst, uint32_t n)
        {
            arm_sort_instance_f32 S;

            arm_sort_init_f32(&S, ARM_SORT_INSERTION, (arm_sort_dir)dir);
            arm_sort_f32(&S, src, dst, n);
        }, true);
    }

    void SortExactF32::test_quick_sort_f32()
    {
        sortCases([](uint32_t dir, float32_t *src, float32_t *dst, uint32_t n)
        {
            arm_sort_instance_f32 S;

            arm_sort_init_f32(&S, ARM_SORT_QUICK, (arm_sort_dir)dir);
            arm_sort_f32(&S, src, dst, n);
        }, true);
    }

    void SortExactF32::test_selection_sort_f32()
    {
        sortCases([](uint32_t dir, float32_t *src, float32_t *dst, uint32_t n)
        {
            arm_sort_instance_f32 S;

            arm_sort_init_f32(&S, ARM_SORT_SELECTION, (arm_sort_dir)dir);
            arm_sort_f32(&S, src, dst, n);
        }, true);
    }

    /* arm_merge_sort_f32 documents pSrc as in,out. */
    void SortExactF32::test_merge_sort_f32()
    {
        sortCases([](uint32_t dir, float32_t *src, float32_t *dst, uint32_t n)
        {
            arm_merge_sort_instance_f32 S;

            arm_merge_sort_init_f32(&S, (arm_sort_dir)dir, &workBuf[GUARD]);
            arm_merge_sort_f32(&S, src, dst, n);
        }, false);
    }

    /* The configuration is the multiplier of the input permutation, then a (size, direction) pair per sort; the
       output holds, for each sort, how many elements are not at their sorted position. */
    void SortExactF32::test_bitonic_sort_large_f32()
    {
        const uint32_t *cfg = configs.ptr();
        const unsigned long nbSorts = (configs.nbSamples() - 1) / 2;
        float32_t *out = output.ptr();

        ASSERT_TRUE(configs.nbSamples() >= 3 && configs.nbSamples() % 2 == 1 && output.nbSamples() == nbSorts);
        for (unsigned long r = 0; r < nbSorts; r++)
        {
            const uint32_t multiplier = cfg[0], n = cfg[1 + 2 * r], dir = cfg[2 + 2 * r];
            arm_sort_instance_f32 S;
            uint32_t wrong = 0;

            ASSERT_TRUE(n >= 1U && n <= LARGE_MAX && dir <= 1U);
            ASSERT_TRUE(multiplier <= 0xFFFFFFFFU / n);
            for (uint32_t i = 0; i < n; i++)
            {
                largeBuf[i] = (float32_t)((i * multiplier) % n);
            }
            arm_sort_init_f32(&S, ARM_SORT_BITONIC, (arm_sort_dir)dir);
            arm_sort_f32(&S, largeBuf, largeBuf, n);
            for (uint32_t i = 0; i < n; i++)
            {
                wrong += (largeBuf[i] != (float32_t)(dir != 0U ? i : n - 1U - i)) ? 1U : 0U;
            }
            out[r] = (float32_t)wrong;
            ASSERT_TRUE(wrong == 0U);
        }
        ASSERT_EMPTY_TAIL(output);
    }

    void SortExactF32::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
       (void)params;
       switch(id)
       {
        case SortExactF32::TEST_BITONIC_SORT_LARGE_F32_8:
          configs.reload(SortExactF32::BITONICLARGE_U32_ID,mgr);
          output.create((configs.nbSamples() - 1) / 2,SortExactF32::OUT_F32_ID,mgr);
        break;

        default:
          inputs.reload(SortExactF32::INPUTS_F32_ID,mgr);
          configs.reload(SortExactF32::CONFIGS_U32_ID,mgr);
          ref.reload(SortExactF32::REFS_F32_ID,mgr);
          output.create(ref.nbSamples(),SortExactF32::OUT_F32_ID,mgr);
        break;
       }
    }

    void SortExactF32::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        output.dump(mgr);
    }
