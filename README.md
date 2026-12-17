# Optimized GPU 2D Euclidean distance map with O(n log n) time

![Speedup over PBA+ on an RTX 3080 Ti Laptop GPU for 7 feature densities and 5 image sizes, up to 5.63 times faster](docs/speedup_vs_pba_plus.png)

This repository contains an optimized CUDA implementation of the exact 2D Euclidean distance transform (EDT). The whole transform takes four kernel launches. A single column kernel performs stack creation, pairwise merging, interval mapping and the final distance evaluation, and the transform needs 10N² bytes of device memory for an N × N image.

The implementation retains the scan, stack and interval algorithm of Manduhu and Jones, *A Work Efficient Parallel Algorithm for Exact Euclidean Distance Transform*, IEEE Transactions on Image Processing 28(11), 5322–5335 (2019), DOI [10.1109/TIP.2019.2916741](https://doi.org/10.1109/TIP.2019.2916741).

## Results against PBA+

The four-kernel EDT was compared with NUS PBA+ 2D. The tests used an NVIDIA GeForce RTX 3080 Ti Laptop GPU (sm_86), float32 output, random images with seed 16, 10 warmups and 100 timed repeats. The comparison harness and the PBA+ source are not part of this repository.

All timings include the transposes. Copies, setup, tuning and CPU checks are excluded. The PBA+ timing includes its final distance kernel. PBA+ was run twice: once with the band parameters (m1, m2, m3) from the NUS paper's tables, and once with parameters tuned on this GPU. The table below uses the tuned runs, which are the stronger baseline. All results matched a CPU reference at every pixel.

Each value is the PBA+ median time divided by our median time, so **above 1 means our method was faster**.

| Feature density | 512² | 1024² | 2048² | 4096² | 8192² |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01% | 1.46 | 1.23 | 1.36 | 1.13 | 0.66 |
| 1% | 1.90 | 1.99 | 1.98 | 1.46 | 0.74 |
| 10% | 3.38 | 3.12 | 2.81 | 1.89 | 0.93 |
| 30% | 4.00 | 3.93 | 3.43 | 2.19 | 1.11 |
| 50% | 4.92 | 4.47 | 3.91 | 2.41 | 1.19 |
| 70% | 5.63 | 4.90 | 4.19 | 2.56 | 1.37 |
| 90% | 5.26 | 5.11 | 4.34 | 2.61 | 1.43 |

Our method was faster than tuned PBA+ in 32 of the 35 settings. PBA+ was faster only at 8192² with a feature density of 10% or less. The advantage grows with feature density and shrinks as image size increases. These results come from one laptop GPU and one random seed. At 8192², the mean and minimum times differ by 10 to 20 percent.

## Run on WSL2

In the repository directory, with a CUDA toolkit and NVIDIA GPU available, run

```bash
bash run_wsl.sh
```

This compiles for the RTX 3080 Ti Laptop GPU (sm_86), runs the correctness check, and measures sides 512, 1024, 2048, 4096 and 8192 at 1% feature probability. The script writes a new `edt-results-*.txt` log. It stops if compilation or verification fails. The optional environment variables ARCH, THREADS, REPEATS and PERCENT override its defaults. For example, on a Jetson Orin NX use `ARCH=sm_87 bash run_wsl.sh`.

To run the individual steps

```bash
nvcc -O3 -std=c++17 -lineinfo -arch=sm_86 main.cu -o edt
./edt --check
./edt --sweep --percent 1 --warmup 10 --repeats 100 --breakdown
```

GNU Make equivalents are `make check` and `make bench`. Keep precise square root enabled for FP32 validation. If switching architectures with Make, first run `make clean`.

## Read the timings

- All timings include both transposes and final distance evaluation. Allocations, input generation, host transfers and CPU validation are outside the measured region. Each full pipeline is timed with CUDA events, and the program prints the median, mean and minimum times and the throughput at the median in Gpixel/s.
- The optional `--breakdown` uses up to 25 separate instrumented repetitions. Their per-kernel medians need not add up to the overall median.
- The column kernel reports shared bytes per block and a theoretical limit on resident blocks per SM obtained from the CUDA occupancy API. A larger image can reduce that limit.

To check the effect of block size at fixed image size and feature density

```bash
for t in 128 256 512; do
    ./edt --size 4096 --threads "$t" --percent 1 --seed 16 --repeats 100
done
```

The row and column kernels use this block size. The number of initial stacks remains 128 for all settings. Try varying `--percent` to 0.1, 5 and 50 to measure the effect of sparsity.

## Correctness

`--check` runs 40 images and checks both FP32 Euclidean and signed INT32 squared distances against an independent CPU reference, 64,901,280 values in total. Cases include fully empty and fully occupied images, a single feature, ties, clipped intervals, partial tiles and sparse inputs across 1,024-pixel boundaries. Small images use brute force. The CPU reference for larger sizes uses monotone divide and conquer without the GPU stack or intersection code.

`--verify` adds a CPU check for the selected benchmark input. Any mismatch stops the run and reports how many values differ and the coordinates of the first one. Add `--squared` for exact squared distances.

```bash
./edt --size 1025 --verify --squared
./edt --size 4096 --percent 5 --verify --breakdown
./edt --input image.pgm --verify --output distances.f32
```

Optional native GPU debugging commands

```bash
compute-sanitizer --tool memcheck ./edt --size 1025 --verify --warmup 0 --repeats 1
compute-sanitizer --tool racecheck ./edt --size 2049 --verify --warmup 0 --repeats 1
compute-sanitizer --tool synccheck ./edt --size 513 --verify --warmup 0 --repeats 1
```

## How the four kernels work

| Launch | Work | Data movement |
| --- | --- | --- |
| 1 | Row scans and minimum selection | The two directions reuse one set of ballots for the same features. The 32-pixel and 1,024-pixel occupancy masks stay in shared memory. Only the minimum horizontal distance is written. |
| 2 | First transpose | 32 × 32 tiles, padded to 33 columns in shared memory, with diagonal block order. |
| 3 | Stack creation, pairwise merging, interval mapping and final distance | Adjacent lanes load adjacent pixels. A block keeps all 128 stacks, their inclusive endpoints and the interval-start labels in shared memory. Seven pairwise merge levels combine the 128 stacks using an exact 64-bit cross-product test. Interval labels refer directly to the surviving stack entries, so no compaction pass or global marker arrays are needed. |
| 4 | Final transpose | Restores the original pixel order and writes the requested output type. |

The column kernel applies the lower-coordinate tie rule and handles empty intervals and missing features. Inside each band the end of one interval supplies the start of the next. FP32 distances are computed from the exact integer squared distance. Image sides need not be multiples of 32 or 1,024.

## Workspace and supported inputs

For a square of side N, the transform allocates 10N² device bytes: the 16-bit input and two 32-bit arrays. The two 32-bit arrays hold 16-bit intermediates during the early launches. These figures exclude the CUDA context, event storage, host memory and allocator overhead.

| Side | Device memory (MiB) |
| ---: | ---: |
| 512 | 2.5 |
| 1024 | 10 |
| 2048 | 40 |
| 4096 | 160 |
| 8192 | 640 |
| 16384 | 2560 |

The valid side range is 1 through 16,384, subject to available resources. The column kernel requests extra shared memory above 48 KiB. The sm_86 build requires 51,776 bytes per block at side 8,192 and 100,928 bytes at 16,384. Use a smaller side if the device cannot meet the request. The default sweep stops at 8,192.

The default image is a 512 by 512 random mask, with feature probability 1% and seed 16. Square P2 and P5 PGM files are accepted, including 16-bit grayscale. Pixels below 127 on a 0 to 255 scale are features. Raw files from `--output` contain N² native-endian row-major values without a header. Empty images produce positive infinity in FP32 mode and INT_MAX in squared mode.

## C++ integration

Include `fused_workspace.cuh` from one CUDA translation unit. Call `compute_fused_GPU(A, B, size)` with host arrays. An optional fourth argument sets the block size to 128, 256 (default) or 512. A short input value is the column x for a feature at (x,y) and SHRT_MAX otherwise. Choose float output for Euclidean distances or int output for squared distances.

```cpp
#include "fused_workspace.cuh"

std::vector<short> a(n * n, SHRT_MAX);      // background
a[y * n + x] = short(x);                    // feature at (x, y)
std::vector<float> d(n * n);
compute_fused_GPU(a.data(), d.data(), n);   // Euclidean distances
```

For repeated launches, construct `FusedWorkspace<float>` or `FusedWorkspace<int>`, upload the encoded input, launch, and download when needed. The workspace exposes a device output pointer. Work uses the default stream.

## Files

| File | Contents |
| --- | --- |
| `fused_workspace.cuh` | `FusedWorkspace`, `compute_fused_GPU` and the four launches |
| `fused_kernels.cuh` | Row kernel and column kernel |
| `matrix_transpose.cuh` | Tiled transpose |
| `stack_creation.cuh`, `stack_merge.cuh`, `step_3.cuh` | Stack test, band merge, interval start and distance output |
| `device_call.cuh`, `edt_common.cuh` | CUDA error checks, device buffers and constants |
| `main.cu` | Command-line benchmark and checks |
| `Init.cuh`, `validation.hpp` | Random and PGM input, raw output and the CPU reference |
| `Makefile`, `run_wsl.sh` | Build, check and benchmark |
| `docs/speedup_vs_pba_plus.png` | Chart at the top of this README |
| `LICENSE`, `CITATION.cff` | Apache License 2.0; citation data for GitHub's "Cite this repository" |

## Validation before delivery

The source was compiled using CUDA 13.1. A separate CPU simulation of the kernels passed the 40-image regression suite, an independent 131-image test set with SciPy and explicit empty-image expectations, and all binary square images through 4 by 4. Additional tests covered masks, long weighted rows and scratch buffer reuse. Simulated checks cannot establish native GPU timing or rule out device-specific races. Run the included checks on the target GPU before using timing results.

## Citation

```bibtex
@article{ParallelEDT,
  author  = {Manduhu, M. and Jones, Mark W.},
  title   = {A Work Efficient Parallel Algorithm for Exact {Euclidean} Distance Transform},
  journal = {IEEE Transactions on Image Processing},
  volume  = {28},
  number  = {11},
  pages   = {5322--5335},
  year    = {2019},
  doi     = {10.1109/TIP.2019.2916741}
}
```

## License

Copyright 2026 Manduhu. The code is licensed under the [Apache License 2.0](LICENSE).
