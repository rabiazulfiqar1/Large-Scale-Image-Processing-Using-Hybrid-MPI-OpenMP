#include "image.h"

typedef struct {
    int radius;
    int size;        // 2*radius + 1
    float *weights;  // size*size, normalized to sum to 1
} Kernel;

Kernel gaussian_make_kernel(int radius, float sigma);

void gaussian_sequential(const Image *input, Image *output, int radius, float sigma);
void gaussian_openmp(const Image *input, Image *output, int radius, float sigma);
void gaussian_distributed(const Image *input, Image *output, int radius, float sigma, int use_openmp);