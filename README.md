# Large-Scale Image Processing with MPI and OpenMP

A C image-processing program with Gaussian blur and Sobel edge detection. It supports sequential, OpenMP, MPI, and hybrid MPI+OpenMP execution on RGB PPM images.

## Requirements

- An MPI implementation that provides `mpicc` and `mpirun`
- GNU Make
- A C compiler with OpenMP support
- Python 3 for benchmarking
- Pillow for JPG/PPM conversion

The commands below use the repository's WSL/Linux workflow.

## Build

From the repository root:

```bash
make
```

This builds the `blur` executable using `mpicc`, C11, OpenMP, and optimization. To remove it:

```bash
make clean
```

The executable name can be overridden without editing the Makefile:

```bash
make TARGET=image_processor
```

## Input and output images

The C program reads and writes binary RGB PPM (`P6`) files with a maximum channel value of 255. Convert JPG images to PPM before processing. Create the output directory if it does not exist:

```bash
mkdir -p output
```

## Run the filters

General command:

```text
./blur [blur|edge] <mode> <input.ppm> <output.ppm>
```

The older command form `./blur <mode> <input.ppm> <output.ppm>` remains supported and runs Gaussian blur.

Example Sobel runs:

```bash
# Sequential
./blur edge seq images/processed/image1.ppm output/image1_edges_seq.ppm

# OpenMP
OMP_NUM_THREADS=12 ./blur edge omp images/processed/image1.ppm output/image1_edges_omp.ppm

# MPI
mpirun -np 4 ./blur edge mpi images/processed/image1.ppm output/image1_edges_mpi.ppm

# Hybrid: 4 MPI processes, 3 OpenMP threads per process
OMP_NUM_THREADS=3 mpirun -np 4 ./blur edge hybrid images/processed/image1.ppm output/image1_edges_hybrid.ppm
```

Replace the input path with an existing PPM file. Sequential and OpenMP modes require one MPI process; when launched directly, the MPI library starts the program as a single process.

Gaussian blur can be run with the same modes, replacing `edge` with `blur`.

## Sobel edge detection

For each pixel, the program:

1. Clamps the 3×3 neighborhood at image boundaries.
2. Converts neighborhood RGB pixels to grayscale using `0.299R + 0.587G + 0.114B`.
3. Applies the standard horizontal and vertical Sobel kernels.
4. Computes `sqrt(Gx² + Gy²)`, rounds it, and clamps it to 0–255.
5. Writes the magnitude to all three output channels, producing a grayscale PPM edge map.

The current implementation uses the raw Sobel magnitude; it has no gain scaling or binary threshold.

## Parallel implementations

- **Sequential:** processes image rows and pixels in order.
- **OpenMP:** parallelizes rows with static scheduling; threads read the input and write separate output pixels.
- **MPI:** rank 0 loads the image, broadcasts dimensions, divides rows across ranks, scatters row chunks, exchanges neighboring halo rows, and gathers the result on rank 0.
- **Hybrid:** uses the same MPI row distribution and halo exchange, with OpenMP parallelizing each rank's local rows. MPI is initialized with `MPI_THREAD_FUNNELED`.

MPI row partitioning handles uneven image heights by assigning remainder rows to the earliest ranks. The distributed filter shares this communication path between Gaussian blur and Sobel. It also releases the root input buffer after scattering and reuses local storage to reduce memory use on large images.

## Benchmark

The benchmark script accepts `blur` or `edge`, the input image, executable, output directory, and number of measured runs. It tests sequential, 12-thread OpenMP, MPI with 2 and 4 processes, and three hybrid configurations. One warm-up run is excluded from the recorded measurements.

Example edge benchmark:

```bash
python3 benchmark.py edge --image images/processed/image1.ppm --runs 5
```

It reports per-run time, average, minimum, maximum, speedup, and efficiency. The edge CSV is written to `output/benchmark_edge_results.csv`; the blur CSV is `output/benchmark_results.csv`. The CSV is written after all configurations complete, so an interrupted benchmark will not produce a new complete results file. Benchmark output images are also written under `output/`.

## JPG/PPM conversion

`src/image_conversion.py` supports folder batches and a single image specified by full path. The default direction is JPG-to-PPM:

```bash
python3 src/image_conversion.py
python3 src/image_conversion.py ppm-to-jpg
```

Convert a specific image and choose its output path with `--input` and `--output`:

```bash
python3 src/image_conversion.py jpg-to-ppm \
  --input "/full/path/to/photo.jpg" \
  --output "/full/path/to/photo.ppm"

python3 src/image_conversion.py ppm-to-jpg \
  --input "/full/path/to/edges.ppm" \
  --output "/full/path/to/edges.jpg"
```

Pillow is required for conversion. In PowerShell, use the project virtual environment and Windows-style paths, for example:

```powershell
.\venv\Scripts\python.exe src\image_conversion.py ppm-to-jpg --input "C:\path\to\image.ppm" --output "C:\path\to\image.jpg"
```
