#ifndef GRAYSCALE_H
#define GRAYSCALE_H

#include "image.h"

/* ------------------------------------------------------------------ */
/* Sequential and OpenMP versions (no MPI needed)                      */
/* Output Image has channels = 1 (one byte per pixel).                 */
/* ------------------------------------------------------------------ */
void grayscale_sequential(const Image *input, Image *output);
void grayscale_openmp(const Image *input, Image *output);

/* Save a 1-channel Image as binary PGM (P5). */
void save_pgm(const char *filename, const Image *image);

/* ------------------------------------------------------------------ */
/* MPI and hybrid (MPI + OpenMP) version                               */
/* Only compiled when building with -DUSE_MPI                          */
/* ------------------------------------------------------------------ */
#ifdef USE_MPI
/*
 * Distributed grayscale. Call on ALL ranks, after MPI_Init.
 *
 *  - Only rank 0 needs a valid `input`; other ranks may pass an Image with
 *    data == NULL.
 *  - On rank 0, `output` receives the full grayscale image (channels = 1).
 *    On other ranks `output` is left untouched.
 *  - use_openmp != 0: each rank also uses OpenMP threads for its rows
 *    (hybrid MPI + OpenMP). use_openmp == 0: pure MPI.
 *  - compute_time: slowest rank's compute time (seconds, valid on rank 0).
 *  - total_time:   scatter + compute + gather (seconds, valid on rank 0).
 *
 * Returns 0 on success, non-zero on error (same value on every rank).
 */
int grayscale_distributed(const Image *input, Image *output, int use_openmp,
                          double *compute_time, double *total_time);
#endif /* USE_MPI */

#endif /* GRAYSCALE_H */