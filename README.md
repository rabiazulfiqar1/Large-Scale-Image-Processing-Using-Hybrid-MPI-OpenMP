# Large-Scale Image Processing with MPI and OpenMP

A C image-processing program with Gaussian blur, Sobel edge detection, grayscale conversion, and sharpening. It supports sequential, OpenMP, MPI, and hybrid MPI+OpenMP execution.

## Requirements

- WSL/Linux: GNU Make, an MPI implementation providing `mpicc` and `mpirun`, and a C compiler with OpenMP support.
- Windows GUI: Python 3 with Tkinter and Pillow.
- Python 3 and Pillow are also required for benchmarking and image conversion.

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

The C command-line program reads binary RGB PPM (`P6`) files with a maximum channel value of 255. Grayscale output is binary PGM (`P5`); blur, edge detection, and sharpening output PPM. The GUI accepts common image formats and converts them for the C backend. Create the output directory if it does not exist:

```bash
mkdir -p output
```

## Run the filters

Command-line usage:

```text
./blur [blur|edge|gray|sharpen] <mode> <input.ppm> <output>
```

The older command form `./blur <mode> <input.ppm> <output.ppm>` remains supported and runs Gaussian blur. Grayscale output should use a `.pgm` filename; the other filters produce PPM data.

Examples:

```bash
# Gaussian blur (21x21 kernel with the current defaults)
./blur blur omp images/processed/image1.ppm output/image1_blur.ppm

# Sobel edge detection
OMP_NUM_THREADS=12 ./blur edge omp images/processed/image1.ppm output/image1_edges.ppm

# Grayscale
OMP_NUM_THREADS=12 ./blur gray omp images/processed/image1.ppm output/image1_gray.pgm

# Sharpen (default strength is 4; increase it for stronger sharpening)
OMP_NUM_THREADS=12 ./blur sharpen omp images/processed/image1.ppm output/image1_sharpened.ppm --strength=8

# MPI and hybrid examples
mpirun -np 4 ./blur edge mpi images/processed/image1.ppm output/image1_edges_mpi.ppm
OMP_NUM_THREADS=3 mpirun -np 4 ./blur sharpen hybrid images/processed/image1.ppm output/image1_sharpened_hybrid.ppm
```

Replace the input path with an existing PPM file. Modes are `seq`, `omp`, `mpi`, and `hybrid`. Sequential and OpenMP modes require one MPI process; when launched directly, the MPI library starts the program as a single process. `OMP_NUM_THREADS` controls OpenMP and hybrid thread counts.

Sharpening accepts the optional `--strength=N` argument. The default is `4`; larger values sharpen more, and `0` disables sharpening.

## Tkinter GUI

On Windows, start the GUI from the repository root with:

```powershell
.\venv\Scripts\python.exe gui.py
```

The GUI lets you choose an image, any of the four filters, and a processing mode. Select **Process image** to run the filter and preview the result; use the separate **Save image...** button to choose where to save it as PNG, JPEG, BMP, or TIFF. OpenMP thread counts and MPI process counts can be configured in the window. Sharpening uses its default strength of 4. Processing is built and run through WSL, so WSL must have `mpicc`, `mpirun`, and GNU Make available.

## Filter algorithms

### Gaussian blur

Applies a normalized two-dimensional Gaussian kernel independently to the red, green, and blue channels. Image boundaries are handled by repeating the nearest edge pixel. The current defaults are radius `10` and sigma `5`, producing a 21×21 kernel; these values are defined in `src/main.c`.

### Sobel edge detection

For each pixel, the program clamps the 3×3 neighborhood at image boundaries, converts it to grayscale using `0.299R + 0.587G + 0.114B`, applies the standard horizontal and vertical Sobel kernels, then computes and clamps `sqrt(Gx² + Gy²)` to 0–255. The magnitude is written to all three channels. The implementation uses raw magnitude with no gain scaling or binary threshold.

### Grayscale

Converts each RGB pixel to one luminance value using the integer BT.601 formula `(299R + 587G + 114B + 500) / 1000`. The result is a one-channel PGM image.

### Sharpen

Applies a 3×3 sharpening filter to each color channel. The default strength `4` corresponds to a center weight of `9` and a weight of `-1` for each of the eight neighbors. `--strength=N` adjusts the effect; output values are clamped to 0–255.

## Parallel implementations

- **Sequential:** processes image rows and pixels in order.
- **OpenMP:** parallelizes rows with static scheduling; threads read the input and write separate output pixels.
- **MPI:** rank 0 loads the image, broadcasts dimensions, partitions rows, distributes row chunks, and gathers the result. Neighborhood filters exchange halo rows as needed.
- **Hybrid:** combines the MPI row partitioning with OpenMP parallelism within each rank. MPI is initialized with `MPI_THREAD_FUNNELED`.

MPI row partitioning handles uneven image heights by assigning remainder rows to the earliest ranks. Gaussian blur exchanges a number of halo rows equal to its radius; Sobel and sharpening use a one-row halo. Grayscale has no neighborhood and requires no halo exchange.

## Benchmark

The benchmark script currently accepts `blur` or `edge` (not grayscale or sharpening), the input image, executable, output directory, and number of measured runs. It tests sequential, 12-thread OpenMP, MPI with 2 and 4 processes, and three hybrid configurations. One warm-up run is excluded from the recorded measurements.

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
