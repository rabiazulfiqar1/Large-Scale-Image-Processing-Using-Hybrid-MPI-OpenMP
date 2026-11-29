#ifndef SHARPEN_H
#define SHARPEN_H

#include "image.h"

/*
 * Image sharpening with the 3x3 kernel
 *
 *     -1 -1 -1
 *     -1  9 -1      (strength 4; see sharpen_set_strength)
 *     -1 -1 -1
 *
 * applied to each of the 3 colour channels. Pixels outside the image are
 * replaced by the nearest edge pixel, and results are clamped to 0..255.
 * Integer arithmetic only, so every version gives byte-identical output.
 *
 * Input and output are 3-channel Images.
 */

/* ------------------------------------------------------------------ */
/* Sequential and OpenMP versions (no MPI needed)                      */
/* ------------------------------------------------------------------ */
/* Sharpening strength in quarters (default 4 = kernel 9 / eight -1s). */
void sharpen_set_strength(int s);
void sharpen_sequential(const Image *input, Image *output);
void sharpen_openmp(const Image *input, Image *output);

/* ------------------------------------------------------------------ */
/* MPI and hybrid (MPI + OpenMP) version                               */
/* Only compiled when building with -DUSE_MPI                          */
/* ------------------------------------------------------------------ */
#ifdef USE_MPI
/*
 * Distributed sharpening. Call on ALL ranks, after MPI_Init.
 *
 *  - Only rank 0 needs a valid `input`; other ranks may pass an Image with
 *    data == NULL.
 *  - On rank 0, `output` receives the full sharpened image (3 channels).
 *  - Rows are split across ranks. Because the kernel reads the row above and
 *    below, neighbouring ranks exchange one "halo" row each (MPI_Sendrecv).
 *  - use_openmp != 0: each rank also uses OpenMP threads (hybrid).
 *  - compute_time: slowest rank's convolution time (valid on rank 0).
 *  - total_time:   scatter + halo exchange + compute + gather (rank 0).
 *
 * Returns 0 on success, non-zero on error (same value on every rank).
 */
int sharpen_distributed(const Image *input, Image *output, int use_openmp,
                        double *compute_time, double *total_time);
#endif /* USE_MPI */

#endif /* SHARPEN_H */