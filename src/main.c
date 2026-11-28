#include "image.h"
#include "gaussian.h"
#include "edge.h"

#include <mpi.h>
#include <omp.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char *argv[])
{
    int provided_thread_level = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(
            &argc,
            &argv,
            MPI_THREAD_FUNNELED,
            &provided_thread_level
        ) != MPI_SUCCESS) {
        fprintf(stderr, "MPI initialization failed.\n");
        return 1;
    }

    int rank, processes;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    if (provided_thread_level < MPI_THREAD_FUNNELED) {
        if (rank == 0)
            fprintf(stderr, "MPI does not provide MPI_THREAD_FUNNELED.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const char *operation = "blur";
    const char *mode;
    const char *input_file;
    const char *output_file;

    if (argc == 4) {
        mode = argv[1];
        input_file = argv[2];
        output_file = argv[3];
    } else if (argc == 5 &&
               (strcmp(argv[1], "blur") == 0 ||
                strcmp(argv[1], "edge") == 0)) {
        operation = argv[1];
        mode = argv[2];
        input_file = argv[3];
        output_file = argv[4];
    } else {
        if (rank == 0) {
            fprintf(stderr,
                    "Usage: ./blur [blur|edge] <mode> <input.ppm> <output.ppm>\n");
            fprintf(stderr, "Modes: seq, omp, mpi, hybrid\n");
        }

        MPI_Finalize();
        return 1;
    }

    int valid_mode =
        strcmp(mode, "seq") == 0 ||
        strcmp(mode, "omp") == 0 ||
        strcmp(mode, "mpi") == 0 ||
        strcmp(mode, "hybrid") == 0;

    if (!valid_mode) {
        if (rank == 0)
            fprintf(stderr, "Invalid execution mode.\n");

        MPI_Finalize();
        return 1;
    }

    if ((strcmp(mode, "seq") == 0 ||
         strcmp(mode, "omp") == 0) &&
         processes != 1) {

        if (rank == 0)
            fprintf(stderr, "Sequential and OpenMP require -np 1.\n");

        MPI_Finalize();
        return 1;
    }

    Image input = {0, 0, 3, NULL};
    Image output = {0, 0, 3, NULL};

    if (rank == 0) {

        input = load_image(input_file);

        if (!input.data) {
            fprintf(stderr, "Image loading failed.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        printf("Input image: %d x %d\n",
               input.width, input.height);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();
    int is_edge = strcmp(operation, "edge") == 0;

    if (strcmp(mode, "seq") == 0) {
        if (rank == 0) {
            if (is_edge)
                sobel_sequential(&input, &output);
            else
                gaussian_sequential(&input, &output);
        }
    }
    else if (strcmp(mode, "omp") == 0) {
        if (rank == 0) {
            if (is_edge)
                sobel_openmp(&input, &output);
            else
                gaussian_openmp(&input, &output);
        }
    }
    else if (strcmp(mode, "mpi") == 0) {
        if (is_edge)
            sobel_distributed(&input, &output, 0);
        else
            gaussian_distributed(&input, &output, 0);
    }
    else if (strcmp(mode, "hybrid") == 0) {
        if (is_edge)
            sobel_distributed(&input, &output, 1);
        else
            gaussian_distributed(&input, &output, 1);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    double end = MPI_Wtime();

    double local_time = end - start;
    double execution_time = 0.0;

    MPI_Reduce(
        &local_time,
        &execution_time,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    if (rank == 0) {

        if (!output.data) {
            fprintf(stderr, "Image processing failed.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        save_image(output_file, &output);

        printf("\n========== %s ==========\n",
               is_edge ? "SOBEL EDGE DETECTION" : "GAUSSIAN BLUR");

        printf("Operation: %s\n", operation);
        printf("Mode: %s\n", mode);
        printf("MPI Processes: %d\n", processes);
        printf("OpenMP Threads: %d\n",
               strcmp(mode, "omp") == 0 ||
               strcmp(mode, "hybrid") == 0
                   ? omp_get_max_threads() : 1);

        printf("Execution Time: %.6f seconds\n",
               execution_time);

        printf("Output: %s\n", output_file);

        printf("==================================\n");
    }

    free_image(&input);
    free_image(&output);

    MPI_Finalize();

    return 0;
}
