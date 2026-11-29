#include "grayscale.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef USE_MPI
#include <mpi.h>
#include <limits.h>
#endif

/* Integer luma (BT.601): the same formula in every version, so all outputs
 * are byte-identical and can be compared directly. */
static inline uint8_t to_gray(const uint8_t *p)
{
    return (uint8_t)((299u * p[0] + 587u * p[1] + 114u * p[2] + 500u) / 1000u);
}

/* ================================================================== */
/* Sequential                                                          */
/* ================================================================== */

static int alloc_output(const Image *input, Image *output)
{
    output->width = input->width;
    output->height = input->height;
    output->channels = 1;
    output->data = malloc((size_t)input->width * input->height);
    return output->data != NULL;
}

void grayscale_sequential(const Image *input, Image *output)
{
    if (!alloc_output(input, output))
        return;

    for (int y = 0; y < input->height; y++) {
        size_t row = (size_t)y * input->width;

        for (int x = 0; x < input->width; x++)
            output->data[row + x] = to_gray(input->data + (row + x) * 3);
    }
}

/* ================================================================== */
/* OpenMP                                                              */
/* ================================================================== */

void grayscale_openmp(const Image *input, Image *output)
{
    if (!alloc_output(input, output))
        return;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < input->height; y++) {
        size_t row = (size_t)y * input->width;

        for (int x = 0; x < input->width; x++)
            output->data[row + x] = to_gray(input->data + (row + x) * 3);
    }
}

/* ================================================================== */
/* Output                                                              */
/* ================================================================== */

void save_pgm(const char *filename, const Image *image)
{
    FILE *file = fopen(filename, "wb");

    if (!file) {
        fprintf(stderr, "Cannot save image.\n");
        return;
    }

    fprintf(file, "P5\n%d %d\n255\n", image->width, image->height);
    fwrite(image->data, 1, (size_t)image->width * image->height, file);
    fclose(file);
}

/* ================================================================== */
/* MPI and hybrid (MPI + OpenMP)   -- built only with -DUSE_MPI        */
/* ================================================================== */
#ifdef USE_MPI

/* Convert `nrows` rows. This is the part OpenMP parallelizes inside a rank. */
static void convert_rows(const uint8_t *in, uint8_t *out,
                         int nrows, int width, int use_openmp)
{
    if (use_openmp) {
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < nrows; y++) {
            size_t row = (size_t)y * width;
            for (int x = 0; x < width; x++)
                out[row + x] = to_gray(in + (row + x) * 3);
        }
    } else {
        for (int y = 0; y < nrows; y++) {
            size_t row = (size_t)y * width;
            for (int x = 0; x < width; x++)
                out[row + x] = to_gray(in + (row + x) * 3);
        }
    }
}

int grayscale_distributed(const Image *input, Image *output, int use_openmp,
                          double *compute_time, double *total_time)
{
    int rank, size, status = 0;
    int dims[2] = {0, 0};
    int width, height, base, extra, fits = 1;
    int *rows = NULL, *in_counts = NULL, *in_displs = NULL;
    int *out_counts = NULL, *out_displs = NULL;
    uint8_t *local_in = NULL, *local_out = NULL;
    size_t start = 0, n;
    int alloc_ok, all_ok;
    double t_total0, t_comp0, t_local;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Everyone needs the image size. */
    if (rank == 0) {
        dims[0] = input->width;
        dims[1] = input->height;
    }
    MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
    width = dims[0];
    height = dims[1];

    rows       = malloc(size * sizeof(int));
    in_counts  = malloc(size * sizeof(int));
    in_displs  = malloc(size * sizeof(int));
    out_counts = malloc(size * sizeof(int));
    out_displs = malloc(size * sizeof(int));

    /* Split rows as evenly as possible: the first `extra` ranks get one more.
     * Grayscale is per-pixel, so no halo rows are needed. */
    base = height / size;
    extra = height % size;
    for (int r = 0; r < size; r++) {
        rows[r] = base + (r < extra ? 1 : 0);

        size_t in_n  = (size_t)rows[r] * width * 3;
        size_t out_n = (size_t)rows[r] * width;
        size_t in_d  = start * width * 3;
        size_t out_d = start * width;

        /* MPI counts/displacements are plain ints. */
        if (in_n > INT_MAX || in_d > INT_MAX)
            fits = 0;

        in_counts[r]  = (int)in_n;
        out_counts[r] = (int)out_n;
        in_displs[r]  = (int)in_d;
        out_displs[r] = (int)out_d;
        start += rows[r];
    }
    if (!fits) {
        if (rank == 0)
            fprintf(stderr, "Image too large for this many MPI processes "
                            "(chunk exceeds 2 GB). Use more processes.\n");
        status = -1;
        goto cleanup;
    }

    /* Buffers. Rank 0 works directly inside the full input/output arrays
     * (its rows are the first ones), which saves a full-size copy. */
    if (rank == 0) {
        output->width = width;
        output->height = height;
        output->channels = 1;
        output->data = malloc((size_t)width * height);
        local_in = input->data;
        local_out = output->data;
    } else {
        n = (size_t)rows[rank] * width;
        local_in = malloc(n ? n * 3 : 1);
        local_out = malloc(n ? n : 1);
    }

    alloc_ok = (local_in != NULL && local_out != NULL);
    MPI_Allreduce(&alloc_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!all_ok) {
        if (rank == 0)
            fprintf(stderr, "Out of memory on at least one process.\n");
        status = -2;
        goto cleanup;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    t_total0 = MPI_Wtime();

    /* 1. Scatter input rows. Root keeps its own part in place. */
    MPI_Scatterv(rank == 0 ? input->data : NULL, in_counts, in_displs,
                 MPI_UNSIGNED_CHAR,
                 rank == 0 ? MPI_IN_PLACE : local_in, in_counts[rank],
                 MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    /* 2. Each rank converts its rows (with OpenMP threads if requested). */
    MPI_Barrier(MPI_COMM_WORLD);
    t_comp0 = MPI_Wtime();
    convert_rows(local_in, local_out, rows[rank], width, use_openmp);
    t_local = MPI_Wtime() - t_comp0;

    /* 3. Gather results. Root's part is already in place in output->data. */
    MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : local_out, out_counts[rank],
                MPI_UNSIGNED_CHAR,
                rank == 0 ? output->data : NULL, out_counts, out_displs,
                MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    t_total0 = MPI_Wtime() - t_total0;

    /* Report the slowest rank's compute time and the total time. */
    MPI_Reduce(&t_local, compute_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_total0, total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

cleanup:
    if (rank != 0) {
        free(local_in);
        free(local_out);
    }
    free(rows);
    free(in_counts);
    free(in_displs);
    free(out_counts);
    free(out_displs);
    return status;
}

#endif /* USE_MPI */