#ifndef EDGE_H
#define EDGE_H

#include "image.h"

void sobel_sequential(
    const Image *input,
    Image *output
);

void sobel_openmp(
    const Image *input,
    Image *output
);

void sobel_distributed(
    Image *input,
    Image *output,
    int use_openmp
);

#endif
