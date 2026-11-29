#include "edge.h"
#include "filter.h"

#include <math.h>
#include <stdlib.h>

static const float kernel_x[3][3] = {
    {-1.0f, 0.0f, 1.0f},
    {-2.0f, 0.0f, 2.0f},
    {-1.0f, 0.0f, 1.0f}
};

static const float kernel_y[3][3] = {
    {-1.0f, -2.0f, -1.0f},
    {0.0f, 0.0f, 0.0f},
    {1.0f, 2.0f, 1.0f}
};

static void sobel_pixel(
    const uint8_t *input,
    int width,
    int height,
    int y,
    int x,
    uint8_t *output
) {
    float gradient_x = 0.0f;
    float gradient_y = 0.0f;

    for (int ky = -1; ky <= 1; ky++) {
        int row = y + ky;
        if (row < 0) row = 0;
        if (row >= height) row = height - 1;

        for (int kx = -1; kx <= 1; kx++) {
            int col = x + kx;
            if (col < 0) col = 0;
            if (col >= width) col = width - 1;

            int index = (row * width + col) * 3;
            float gray =
                0.299f * input[index] +
                0.587f * input[index + 1] +
                0.114f * input[index + 2];

            gradient_x += gray * kernel_x[ky + 1][kx + 1];
            gradient_y += gray * kernel_y[ky + 1][kx + 1];
        }
    }

    float magnitude = (int)roundf(sqrtf(
        gradient_x * gradient_x + gradient_y * gradient_y)
    );

    if (magnitude < 0) magnitude = 0;
    if (magnitude > 255) magnitude = 255;

    output[0] = (uint8_t)magnitude;
    output[1] = (uint8_t)magnitude;
    output[2] = (uint8_t)magnitude;
}

static void sobel_apply(
    const Image *input,
    Image *output,
    int use_openmp
) {
    output->width = input->width;
    output->height = input->height;
    output->channels = 3;

    size_t size = (size_t)input->width * input->height * 3;
    output->data = malloc(size);

    if (!output->data)
        return;

    int y;
    #pragma omp parallel for schedule(static) if(use_openmp)
    for (y = 0; y < input->height; y++) {
        for (int x = 0; x < input->width; x++) {
            int index = (y * input->width + x) * 3;
            sobel_pixel(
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

void sobel_sequential(const Image *input, Image *output)
{
    sobel_apply(input, output, 0);
}

void sobel_openmp(const Image *input, Image *output)
{
    sobel_apply(input, output, 1);
}

void sobel_distributed(
    Image *input,
    Image *output,
    int use_openmp
) {
    distributed_filter(input, output, use_openmp, sobel_pixel);
}
