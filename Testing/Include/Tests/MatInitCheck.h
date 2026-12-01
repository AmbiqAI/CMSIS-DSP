#ifndef MAT_INIT_CHECK_H
#define MAT_INIT_CHECK_H

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "Error.h"

/*
 Checks one arm_mat_init_<type>: every field is set as given for each shape (0 x N and N x 0 included, up to
 the uint16_t limit) and data pointer (NULL included), whatever the instance held before, and the call
 writes nothing outside the instance or into the data.
*/
namespace MatInitCheck {

struct Shape
{
    uint16_t rows;
    uint16_t cols;
};

const Shape kShapes[] = {{0, 0},     {0, 1},     {0, 7},     {0, 65535}, {1, 0},     {7, 0},
                         {65535, 0}, {1, 1},     {2, 3},     {3, 2},     {16, 16},   {1, 65535},
                         {65535, 1}, {0x1234, 0x00FF},       {0x00FF, 0x1234},       {65535, 65535}};

template <typename M, typename T, typename Init> void check(Init init)
{
    struct Guarded
    {
        uint8_t before[16];
        M m;
        uint8_t after[16];
    };
    T data[4];
    T *const pointers[] = {data, data + 1, nullptr};
    uint8_t dataCopy[sizeof(data)];
    uint8_t expectedBytes[sizeof(Guarded)];
    memset(data, 0x3C, sizeof(data));
    memcpy(dataCopy, data, sizeof(data));

    for (const uint8_t fill : {(uint8_t)0x00, (uint8_t)0xA5, (uint8_t)0xFF})
        for (const Shape &s : kShapes)
            for (T *p : pointers)
            {
                Guarded g;
                memset(&g, fill, sizeof(g));
                memcpy(expectedBytes, &g, sizeof(g));
                init(&g.m, s.rows, s.cols, p);
                ASSERT_TRUE(g.m.numRows == s.rows);
                ASSERT_TRUE(g.m.numCols == s.cols);
                ASSERT_TRUE(g.m.pData == p);
                ASSERT_TRUE(memcmp(g.before, expectedBytes, sizeof(g.before)) == 0);
                ASSERT_TRUE(memcmp(g.after, expectedBytes + offsetof(Guarded, after), sizeof(g.after)) == 0);
                ASSERT_TRUE(memcmp(data, dataCopy, sizeof(data)) == 0);
            }
}

}

#endif
