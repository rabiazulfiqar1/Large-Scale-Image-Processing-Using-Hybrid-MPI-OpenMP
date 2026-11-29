#include "gaussian.h"
#include "filter.h"

#include <stdlib.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

// 3x3 Gaussian kernel
static const float kernel[3][3] = {
    {1.0f, 2.0f, 1.0f},
    {2.0f, 4.0f, 2.0f},
    {1.0f, 2.0f, 1.0f}
};

static void gaussian_pixel(
    const uint8_t *input,
    int width,
    int height,
    int y,
    int x,
    uint8_t *output
) {
    for (int channel = 0; channel < 3; channel++) {
        float sum = 0.0f;

        for (int ky = -1; ky <= 1; ky++) {
            for (int kx = -1; kx <= 1; kx++) {
                int row = y + ky;
                int col = x + kx;

                if (row < 0) row = 0;
                if (row >= height) row = height - 1;
                if (col < 0) col = 0;
                if (col >= width) col = width - 1;

                int index = (row * width + col) * 3 + channel;
                sum += input[index] * kernel[ky + 1][kx + 1];
            }
        }

        sum /= 16.0f;
        int result = (int)roundf(sum);

        if (result < 0) result = 0;
        if (result > 255) result = 255;

        output[channel] = (uint8_t)result;
    }
}

// Sequential implementation
void gaussian_sequential(
    const Image *input,
    Image *output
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

    for (int y = 0; y < input->height; y++) {
        for (int x = 0; x < input->width; x++) {
            int index = (y * input->width + x) * 3;
            gaussian_pixel(
                input->data,
                input->width,
                input->height,
                y,
                x,
                output->data + index
            );
        }
    }
}

// OpenMP implementation
void gaussian_openmp(
    const Image *input,
    Image *output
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

    int y;
    #pragma omp parallel for schedule(static)
    for (y = 0; y < input->height; y++) {
        for (int x = 0; x < input->width; x++) {
            int index = (y * input->width + x) * 3;
            gaussian_pixel(
                input->data,
                input->width,
                input->height,
                y,
                x,
                output->data + index
            );
        }
    }
}

void gaussian_distributed(
    Image *input,
    Image *output,
    int use_openmp
) {
    distributed_filter(input, output, use_openmp, gaussian_pixel);
}
