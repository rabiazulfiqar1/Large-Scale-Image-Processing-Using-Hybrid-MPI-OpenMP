#ifndef FILTER_H
#define FILTER_H

#include "image.h"

typedef void (*PixelFilter)(
    const uint8_t *input,
    int width,
    int height,
    int y,
    int x,
    uint8_t *output
);

void distributed_filter(
    Image *input,
    Image *output,
    int use_openmp,
    PixelFilter filter
);

#endif
