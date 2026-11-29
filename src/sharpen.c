#include "sharpen.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_MPI
#include <mpi.h>
#include <limits.h>
#endif

/* ================================================================== */
/* Shared core: used by every version so results are identical         */
/* ================================================================== */

static inline uint8_t clamp255(int v)
{
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

/* Strength in quarters: out = c + strength/4 * (8*c - sum of 8 neighbours).
 * 4 = the classic 3x3 kernel (centre 9, eight -1s). Larger = stronger. */
static int g_strength = 4;

void sharpen_set_strength(int s) { g_strength = s < 0 ? 0 : s; }

/* One output pixel (3 channels). xl / xr are the left / right neighbour
 * columns, already clamped to the image. */
static inline void sharpen_pixel(const uint8_t *up, const uint8_t *cur,
                                 const uint8_t *down, uint8_t *out,
                                 int x, int xl, int xr)
{
    size_t o  = 3 * (size_t)x;
    size_t ol = 3 * (size_t)xl;
    size_t orr = 3 * (size_t)xr;

    for (int c = 0; c < 3; c++) {
        int p = cur[o + c];
        int sum = up[ol + c] + up[o + c] + up[orr + c]
                + cur[ol + c] + cur[orr + c]
                + down[ol + c] + down[o + c] + down[orr + c];
        int v = p + (g_strength * (8 * p - sum)) / 4;
        out[o + c] = clamp255(v);
    }
}

/* One full output row of width w. up / cur / down are the rows above, at, and
 * below it (the caller supplies clamped or halo rows at the image edges). */
static void sharpen_row(const uint8_t *up, const uint8_t *cur,
                        const uint8_t *down, uint8_t *out, int w)
{
    sharpen_pixel(up, cur, down, out, 0, 0, w > 1 ? 1 : 0);

    for (int x = 1; x < w - 1; x++)
        sharpen_pixel(up, cur, down, out, x, x - 1, x + 1);

    if (w > 1)
        sharpen_pixel(up, cur, down, out, w - 1, w - 2, w - 1);
}

static int alloc_output(const Image *input, Image *output)
{
    output->width = input->width;
    output->height = input->height;
    output->channels = 3;
    output->data = malloc((size_t)input->width * input->height * 3);
    return output->data != NULL;
}

/* ================================================================== */
/* Sequential                                                          */
/* ================================================================== */

void sharpen_sequential(const Image *input, Image *output)
{
    if (!alloc_output(input, output))
        return;

    const int w = input->width, h = input->height;
    const size_t rb = (size_t)w * 3;

    for (int y = 0; y < h; y++) {
        const uint8_t *up   = input->data + (size_t)(y > 0 ? y - 1 : 0) * rb;
        const uint8_t *cur  = input->data + (size_t)y * rb;
        const uint8_t *down = input->data + (size_t)(y < h - 1 ? y + 1 : h - 1) * rb;

        sharpen_row(up, cur, down, output->data + (size_t)y * rb, w);
    }
}

/* ================================================================== */
/* OpenMP                                                              */
/* ================================================================== */

void sharpen_openmp(const Image *input, Image *output)
{
    if (!alloc_output(input, output))
        return;

    const int w = input->width, h = input->height;
    const size_t rb = (size_t)w * 3;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++) {
        const uint8_t *up   = input->data + (size_t)(y > 0 ? y - 1 : 0) * rb;
        const uint8_t *cur  = input->data + (size_t)y * rb;
        const uint8_t *down = input->data + (size_t)(y < h - 1 ? y + 1 : h - 1) * rb;

        sharpen_row(up, cur, down, output->data + (size_t)y * rb, w);
    }
}

/* ================================================================== */
/* MPI and hybrid (MPI + OpenMP)   -- built only with -DUSE_MPI        */
/* ================================================================== */
#ifdef USE_MPI

/*
 * Each rank holds its block of rows plus one halo row above and below:
 *
 *      local_in row 0          halo from the rank above (or a copy of row 1
 *                              at the top of the image)
 *      local_in rows 1..n      this rank's own rows
 *      local_in row n+1        halo from the rank below (or a copy of row n
 *                              at the bottom of the image)
 */
int sharpen_distributed(const Image *input, Image *output, int use_openmp,
                        double *compute_time, double *total_time)
{
    int rank, size, status = 0;
    int dims[2] = {0, 0};
    int width, height, base, extra, nrows, fits = 1;
    int *rows = NULL, *counts = NULL, *displs = NULL;
    uint8_t *local_in = NULL, *local_out = NULL;
    size_t rb, start = 0;
    int alloc_ok, all_ok, up_rank, down_rank;
    double t_total0, t_comp0, t_local;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) {
        dims[0] = input->width;
        dims[1] = input->height;
    }
    MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
    width = dims[0];
    height = dims[1];
    rb = (size_t)width * 3;

    rows   = malloc(size * sizeof(int));
    counts = malloc(size * sizeof(int));
    displs = malloc(size * sizeof(int));

    /* Even row split: the first `extra` ranks get one more row. When there
     * are more ranks than rows, the last ranks get 0 rows (they still take
     * part in the collective calls). */
    base = height / size;
    extra = height % size;
    if (rb > (size_t)INT_MAX)
        fits = 0;
    for (int r = 0; r < size; r++) {
        rows[r] = base + (r < extra ? 1 : 0);

        size_t n = (size_t)rows[r] * rb;
        size_t d = start * rb;
        if (n > INT_MAX || d > INT_MAX)   /* MPI counts are plain ints */
            fits = 0;

        counts[r] = (int)n;
        displs[r] = (int)d;
        start += rows[r];
    }
    if (!fits) {
        if (rank == 0)
            fprintf(stderr, "Image too large for this many MPI processes "
                            "(chunk exceeds 2 GB). Use more processes.\n");
        status = -1;
        goto cleanup;
    }
    nrows = rows[rank];

    /* Buffers. Rank 0 writes its results straight into output->data. */
    local_in = malloc((size_t)(nrows + 2) * rb);
    if (rank == 0) {
        output->width = width;
        output->height = height;
        output->channels = 3;
        output->data = malloc((size_t)width * height * 3);
        local_out = output->data;
    } else {
        local_out = malloc(nrows > 0 ? (size_t)nrows * rb : 1);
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

    /* 1. Scatter rows into the middle of local_in (leaving room for halos). */
    MPI_Scatterv(rank == 0 ? input->data : NULL, counts, displs,
                 MPI_UNSIGNED_CHAR,
                 local_in + rb, counts[rank], MPI_UNSIGNED_CHAR,
                 0, MPI_COMM_WORLD);

    /* 2. Halo exchange. Pre-fill both halos with a copy of the edge row
     * (that is the edge clamping at the top and bottom of the image), then
     * let MPI_Sendrecv overwrite them where a neighbour exists. */
    if (nrows > 0) {
        uint8_t *first = local_in + rb;
        uint8_t *last  = local_in + (size_t)nrows * rb;
        uint8_t *halo_top = local_in;
        uint8_t *halo_bot = local_in + (size_t)(nrows + 1) * rb;

        memcpy(halo_top, first, rb);
        memcpy(halo_bot, last, rb);

        up_rank   = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
        down_rank = (rank + 1 < size && rows[rank + 1] > 0) ? rank + 1
                                                            : MPI_PROC_NULL;

        /* my first row goes up; the row below me arrives in my bottom halo */
        MPI_Sendrecv(first, (int)rb, MPI_UNSIGNED_CHAR, up_rank, 0,
                     halo_bot, (int)rb, MPI_UNSIGNED_CHAR, down_rank, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        /* my last row goes down; the row above me arrives in my top halo */
        MPI_Sendrecv(last, (int)rb, MPI_UNSIGNED_CHAR, down_rank, 1,
                     halo_top, (int)rb, MPI_UNSIGNED_CHAR, up_rank, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    /* 3. Convolve own rows. */
    MPI_Barrier(MPI_COMM_WORLD);
    t_comp0 = MPI_Wtime();

    if (use_openmp) {
        #pragma omp parallel for schedule(static)
        for (int i = 1; i <= nrows; i++)
            sharpen_row(local_in + (size_t)(i - 1) * rb,
                        local_in + (size_t)i * rb,
                        local_in + (size_t)(i + 1) * rb,
                        local_out + (size_t)(i - 1) * rb, width);
    } else {
        for (int i = 1; i <= nrows; i++)
            sharpen_row(local_in + (size_t)(i - 1) * rb,
                        local_in + (size_t)i * rb,
                        local_in + (size_t)(i + 1) * rb,
                        local_out + (size_t)(i - 1) * rb, width);
    }
    t_local = MPI_Wtime() - t_comp0;

    /* 4. Gather. Rank 0's rows are already in place in output->data. */
    MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : local_out, counts[rank],
                MPI_UNSIGNED_CHAR,
                rank == 0 ? output->data : NULL, counts, displs,
                MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    t_total0 = MPI_Wtime() - t_total0;

    MPI_Reduce(&t_local, compute_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_total0, total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

cleanup:
    free(local_in);
    if (rank != 0)
        free(local_out);
    free(rows);
    free(counts);
    free(displs);
    return status;
}

#endif /* USE_MPI */