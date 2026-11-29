#include "gaussian.h"

#include <stdlib.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

// Build a normalized (2*radius+1) x (2*radius+1) Gaussian kernel.
// If sigma <= 0, a default of radius / 3 is used.
// Caller must free(k.weights).
Kernel gaussian_make_kernel(int radius, float sigma) {
    Kernel k;

    if (radius < 1) radius = 1;
    if (sigma <= 0.0f) sigma = radius / 3.0f;
    if (sigma < 0.1f) sigma = 0.1f;

    k.radius = radius;
    k.size = 2 * radius + 1;
    k.weights = malloc(sizeof(float) * (size_t)k.size * k.size);

    if (!k.weights)
        return k;

    float sum = 0.0f;

    for (int y = -radius; y <= radius; y++) {
        for (int x = -radius; x <= radius; x++) {
            float w = expf(-(float)(x * x + y * y) /
                           (2.0f * sigma * sigma));
            k.weights[(y + radius) * k.size + (x + radius)] = w;
            sum += w;
        }
    }

    // Normalize so weights sum to 1
    for (int i = 0; i < k.size * k.size; i++)
        k.weights[i] /= sum;

    return k;
}

// Calculate one output pixel channel
static unsigned char calculate_pixel(
    const unsigned char *input,
    int width,
    int height,
    int y,
    int x,
    int channel,
    const Kernel *k
) {
    float sum = 0.0f;
    int r = k->radius;

    for (int ky = -r; ky <= r; ky++) {

        int row = y + ky;

        // Clamp vertical boundaries
        if (row < 0) row = 0;
        if (row >= height) row = height - 1;

        for (int kx = -r; kx <= r; kx++) {

            int col = x + kx;

            // Clamp horizontal boundaries
            if (col < 0) col = 0;
            if (col >= width) col = width - 1;

            int index = (row * width + col) * 3 + channel;

            sum += input[index] *
                   k->weights[(ky + r) * k->size + (kx + r)];
        }
    }

    // Round and clamp
    int result = (int)roundf(sum);

    if (result < 0) result = 0;
    if (result > 255) result = 255;

    return (unsigned char)result;
}

// Sequential implementation
void gaussian_sequential(
    const Image *input,
    Image *output,
    int radius,
    float sigma
) {
    output->width = input->width;
    output->height = input->height;
    output->channels = 3;

    size_t size =
        (size_t)input->width *
        input->height * 3;

    output->data = malloc(size);

    if (!output->data)
        return;

    Kernel k = gaussian_make_kernel(radius, sigma);

    if (!k.weights) {
        free(output->data);
        output->data = NULL;
        return;
    }

    for (int y = 0; y < input->height; y++) {

        for (int x = 0; x < input->width; x++) {

            for (int c = 0; c < 3; c++) {

                int index = (y * input->width + x) * 3 + c;

                output->data[index] =
                    calculate_pixel(
                        input->data,
                        input->width,
                        input->height,
                        y, x, c,
                        &k
                    );
            }
        }
    }

    free(k.weights);
}

// OpenMP implementation
void gaussian_openmp(
    const Image *input,
    Image *output,
    int radius,
    float sigma
) {
    output->width = input->width;
    output->height = input->height;
    output->channels = 3;

    size_t size =
        (size_t)input->width *
        input->height * 3;

    output->data = malloc(size);

    if (!output->data)
        return;

    Kernel k = gaussian_make_kernel(radius, sigma);

    if (!k.weights) {
        free(output->data);
        output->data = NULL;
        return;
    }

    int y;
    #pragma omp parallel for schedule(static)
    for (y = 0; y < input->height; y++) {
        int x;
        for (x = 0; x < input->width; x++) {
            int c;
            for (c = 0; c < 3; c++) {

                int index = (y * input->width + x) * 3 + c;

                output->data[index] =
                    calculate_pixel(
                        input->data,
                        input->width,
                        input->height,
                        y, x, c,
                        &k
                    );
            }
        }
    }

    free(k.weights);
}