/*
 * Image filter driver. One source file, two programs:
 *
 * Build WITHOUT -DUSE_MPI  ->  sequential + OpenMP comparison
 *     Usage:  gray input.ppm output [threads] [--filter=NAME]
 *     Runs the sequential and OpenMP versions, checks they match, and prints
 *     the speedup.
 *
 * Build WITH -DUSE_MPI     ->  MPI and hybrid (MPI + OpenMP)
 *     Usage:  mpiexec -n <procs> mpi_gray input.ppm output [threads] [verify]
 *                     [--filter=NAME]
 *       threads = 1 (default): pure MPI
 *       threads > 1          : hybrid, that many OpenMP threads per process
 *       verify               : also run the sequential version on rank 0 and
 *                              compare (needs extra memory)
 *
 * Filters (--filter=NAME, default "gray"):
 *     gray     RGB -> grayscale          (output: .pgm, 1 channel)
 *     sharpen  3x3 sharpening kernel     (output: .ppm, 3 channels)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "image.h"
#include "grayscale.h"   /* also declares grayscale_distributed() when USE_MPI is defined */
#include "sharpen.h"     /* also declares sharpen_distributed()   when USE_MPI is defined */

typedef void (*filter_fn)(const Image *, Image *);
#ifdef USE_MPI
typedef int (*dist_fn)(const Image *, Image *, int, double *, double *);
#endif

/* Find and remove a "--filter=NAME" argument. Returns NAME, or "gray". */
static const char *take_filter(int *argc, char **argv)
{
    const char *name = "gray";
    int i = 1;

    while (i < *argc) {
        if (strncmp(argv[i], "--filter=", 9) == 0) {
            name = argv[i] + 9;
            for (int j = i; j < *argc - 1; j++)
                argv[j] = argv[j + 1];
            (*argc)--;
        } else {
            i++;
        }
    }
    return name;
}

/* Find and remove "--strength=N". Returns N, or 4. */
static int take_strength(int *argc, char **argv)
{
    int v = 4, i = 1;
    while (i < *argc) {
        if (strncmp(argv[i], "--strength=", 11) == 0) {
            v = atoi(argv[i] + 11);
            for (int j = i; j < *argc - 1; j++) argv[j] = argv[j + 1];
            (*argc)--;
        } else i++;
    }
    return v;
}

static int known_filter(const char *name)
{
    return strcmp(name, "gray") == 0 || strcmp(name, "sharpen") == 0;
}

/* 1 channel -> PGM, 3 channels -> PPM */
static void save_output(const char *path, const Image *img)
{
    if (img->channels == 1)
        save_pgm(path, img);
    else
        save_image(path, img);
}

#ifndef USE_MPI
/* ================================================================== */
/* Sequential + OpenMP                                                 */
/* ================================================================== */

#ifndef _OPENMP
#include <time.h>
#endif

static double now(void)
{
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

int main(int argc, char **argv)
{
    const char *filter = take_filter(&argc, argv);
    sharpen_set_strength(take_strength(&argc, argv));

    if (argc < 3 || !known_filter(filter)) {
        fprintf(stderr,
                "Usage: %s input.ppm output [threads] [--filter=gray|sharpen]\n",
                argv[0]);
        return 1;
    }

    int is_gray = (strcmp(filter, "gray") == 0);
    filter_fn seq_fn = is_gray ? grayscale_sequential : sharpen_sequential;
    filter_fn par_fn = is_gray ? grayscale_openmp     : sharpen_openmp;

#ifdef _OPENMP
    if (argc >= 4)
        omp_set_num_threads(atoi(argv[3]));
    printf("OpenMP threads: %d\n", omp_get_max_threads());
#endif
    printf("Filter: %s\n", filter);

    double t = now();
    Image in = load_image(argv[1]);
    double t_load = now() - t;
    if (!in.data)
        return 1;
    printf("Loaded %d x %d (%.2f s)\n", in.width, in.height, t_load);

    Image seq = {0}, par = {0};

    t = now();
    seq_fn(&in, &seq);
    double t_seq = now() - t;

    t = now();
    par_fn(&in, &par);
    double t_par = now() - t;

    if (!seq.data || !par.data) {
        fprintf(stderr, "Out of memory.\n");
        return 1;
    }

    size_t n = (size_t)in.width * in.height * seq.channels;
    printf("Sequential : %.3f s\n", t_seq);
    printf("OpenMP     : %.3f s   (speedup %.2fx)\n", t_par, t_seq / t_par);
    printf("Outputs match: %s\n", memcmp(seq.data, par.data, n) == 0 ? "YES" : "NO");

    save_output(argv[2], &seq);

    free_image(&in);
    free_image(&seq);
    free_image(&par);
    return 0;
}

#else
/* ================================================================== */
/* MPI and hybrid (MPI + OpenMP)                                       */
/* ================================================================== */

int main(int argc, char **argv)
{
    int provided, rank, size;

    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *filter = take_filter(&argc, argv);
    sharpen_set_strength(take_strength(&argc, argv));

    if (argc < 3 || !known_filter(filter)) {
        if (rank == 0)
            fprintf(stderr,
                    "Usage: mpiexec -n <procs> %s input.ppm output "
                    "[threads] [verify] [--filter=gray|sharpen]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    int is_gray = (strcmp(filter, "gray") == 0);
    dist_fn   dist_fn_ = is_gray ? grayscale_distributed : sharpen_distributed;
    filter_fn seq_fn   = is_gray ? grayscale_sequential  : sharpen_sequential;

    int threads = (argc >= 4) ? atoi(argv[3]) : 1;
    if (threads < 1)
        threads = 1;
    int verify = (argc >= 5 && strcmp(argv[4], "verify") == 0);
    int use_openmp = (threads > 1);

#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    Image in = {0, 0, 3, NULL};
    Image out = {0, 0, 1, NULL};

    if (rank == 0) {
        double t = MPI_Wtime();
        in = load_image(argv[1]);
        if (!in.data)
            MPI_Abort(MPI_COMM_WORLD, 1);
        printf("Loaded %d x %d (%.2f s)\n", in.width, in.height,
               MPI_Wtime() - t);
    }

    double t_comp = 0.0, t_total = 0.0;
    int rc = dist_fn_(&in, &out, use_openmp, &t_comp, &t_total);
    if (rc != 0)
        MPI_Abort(MPI_COMM_WORLD, 1);

    if (rank == 0) {
        printf("Filter: %s\n", filter);
        printf("Mode: %d MPI process(es) x %d thread(s)%s\n", size, threads,
               use_openmp ? "  [hybrid]" : "  [pure MPI]");
        printf("Compute (slowest rank): %.3f s\n", t_comp);
        printf("Total (scatter+compute+gather): %.3f s\n", t_total);

        if (verify) {
            Image seq = {0, 0, 1, NULL};
            double t = MPI_Wtime();
            seq_fn(&in, &seq);
            double t_seq = MPI_Wtime() - t;

            if (!seq.data) {
                fprintf(stderr, "Out of memory for verification.\n");
            } else {
                size_t n = (size_t)in.width * in.height * out.channels;
                printf("Sequential: %.3f s\n", t_seq);
                printf("Speedup vs sequential: %.2fx (compute only), "
                       "%.2fx (total)\n", t_seq / t_comp, t_seq / t_total);
                printf("Outputs match: %s\n",
                       memcmp(seq.data, out.data, n) == 0 ? "YES" : "NO");
                free_image(&seq);
            }
        }

        save_output(argv[2], &out);
        free_image(&in);
        free_image(&out);
    }

    MPI_Finalize();
    return 0;
}

#endif /* USE_MPI */