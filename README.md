# cuDRC-mini

cuDRC-mini is a compact C++17/CUDA implementation of one design-rule-checking
problem: find every pair of axis-aligned rectangles whose Euclidean
edge-to-edge distance is smaller than a required spacing.

The default benchmark compares complete, independent CPU and GPU paths. The GPU
receives the raw rectangles and constructs its own uniform spatial index; it
does not reuse the CPU index. Two optimized CUDA checkers and an opt-in,
deliberately quadratic CUDA baseline return exact violation pairs for
cross-validation.

This is an algorithm and benchmarking project, not a production DRC engine. It
handles one layer, one spacing rule, and rectangles generated in memory.

## Highlights

- GPU-side index construction from raw rectangles using reduction, radix sort,
  and scans—without a contended per-rectangle scatter atomic.
- A shared host/device candidate traversal and exact 64-bit distance predicate.
- Exact-size two-pass compaction and faster one-pass warp-aggregated append.
- An optional all-pairs CUDA kernel with no spatial pruning, prefix scan,
  shared-memory tiling, or warp aggregation.
- Independent CPU/GPU grid metadata, candidate counts, and exact output sets
  checked on every benchmark run.

## Reference benchmark

Measured July 29, 2026 on:

- AMD Ryzen 7 4800H, 8 cores / 16 hardware threads
- NVIDIA GeForce GTX 1650 Ti, driver 610.43.02
- GCC 16.1.1 and CUDA 13.3
- Release build targeting compute capability 7.5

The command used one million deterministic rectangles, spacing 5, seed 42, 16
CPU threads, and 50 timed CUDA repetitions. The table reports the median of
five process runs for each metric; complete totals are medianed independently
and therefore need not equal the sum of the displayed component medians.

```bash
./build/cudrc-mini 1000000 5 50 16 42
```

CPU timings:

| Measurement | Time |
|---|---:|
| Spatial-index construction, 1 thread | 96.316 ms |
| Check only, 1 thread | 89.870 ms |
| Total: 1-thread index + 1-thread check | 186.186 ms |
| Check only, 16 threads | 18.141 ms |
| Total: 1-thread index + 16-thread check | 114.241 ms |

CPU index construction is single-threaded. The 16-thread setting applies to
the check only; its total therefore includes the same single-thread index time.

GPU timings:

| Measurement | Two-pass | Warp-append |
|---|---:|---:|
| Host input validation | 1.471 ms | 1.471 ms |
| Raw-rectangle upload | 2.394 ms | 2.394 ms |
| GPU spatial-index construction | 4.761 ms | 4.761 ms |
| Check only, average of 50 | 1.637 ms | 1.173 ms |
| Result download | 0.958 ms | 0.953 ms |
| Measured total | 11.331 ms | 10.950 ms |

The GPU-built and CPU-built grids had the same `1120 x 1120` dimensions and
retained the same 3,588,725 candidates from 499,999,500,000 possible unordered
pairs. Every implementation returned the same 688,539 violation pairs.

| Comparison | Two-pass | Warp-append |
|---|---:|---:|
| GPU index vs CPU index | 20.23x | 20.23x |
| Check only vs CPU, 1 thread | 54.90x | 76.62x |
| Check only vs CPU, 16 threads | 11.08x | 15.47x |
| Measured total vs CPU 1-thread total | 16.43x | 17.00x |
| Measured total vs CPU 16-thread-check total | 10.08x | 10.43x |

These are reference measurements, not portable performance promises. CPU and
GPU clocks, power limits, thermals, toolkit versions, and input density can
change the result materially.

### Timing boundaries

The benchmark reports components so comparisons remain auditable:

- Data generation is excluded from every CPU and GPU total.
- CPU total is index construction plus checking. CPU checking includes thread
  creation, traversal, output collection, and worker-result merging.
- GPU measured total is host input validation, one raw host-to-device copy, one
  device index build, average checker compute, and that checker's result
  download.
- GPU index time includes the allocations and scalar synchronization performed
  inside index construction.
- One-time CUDA initialization, the raw-input device allocation, checker
  workspace allocation, checker warm-up, and final host-side result sorting are
  excluded. CPU result sorting is excluded as well.

The benchmark is therefore a measured steady-state pipeline decomposition, not
the wall-clock duration of the public function call.

## Pipeline design

```mermaid
flowchart LR
    A[Raw Layout] -->|H2D rectangles| B[Maximum extent reduction]
    B --> C[Cell keys + original IDs]
    C --> D[CUB radix sort by cell]
    D --> E[Run ends + inclusive-max scan]
    E --> F[Ordered rectangles and cell metadata]
    F --> G[Candidate-capacity reduction]
    G --> H{Checker}
    H --> I[Two-pass count / scan / write]
    H --> J[Warp-aggregated append]
    F -. grid ignored .-> K[Naive all-pairs baseline]
```

### GPU spatial-index construction

Host-side index orchestration is isolated in `src/gpu_grid_builder.cu`, with
its device kernels in `src/gpu_grid_kernels.cu`. Checking follows the same
split between `src/gpu_checker.cu` and `src/gpu_checker_kernels.cu`.

1. A block reduction finds the maximum rectangle extent with one global atomic
   per block.
2. One thread per rectangle computes its linear cell key and original ID.
3. CUB radix-sorts `(cell key, original ID)` pairs using only the significant
   key bits.
4. Threads mark the end of each sorted cell run. An in-place inclusive maximum
   scan fills offsets for occupied and empty cells alike.
5. One thread per cell fills retained cell coordinates and counts the
   geometry-free candidate capacity in the same pass. The builder also gathers
   rectangles into cell order.
6. A CUB reduction produces the exact candidate capacity used by warp-append
   allocation. Retained cell coordinates avoid division during checking.

The reference profile shows no single pathological construction kernel. Key
generation took about 0.13 ms, radix-sort kernels about 0.71 ms in total,
run-end marking plus offset scan about 0.15 ms, fused cell finalization about
0.16 ms, and the reordered rectangle gather—the largest construction
kernel—about 1.20 ms. The reported index time is higher because it deliberately
includes construction allocations, launches, and synchronization.

### Why the 3 x 3 neighborhood is sufficient

The cell size is:

```text
maximum rectangle extent + indexed spacing
```

Rectangles are assigned by center. Under that invariant, rectangles whose
assigned cells differ by at least two positions on either axis cannot violate
the spacing rule. Each rectangle therefore visits only its cell and the eight
neighbors. Requiring the second ordered index to be greater than the first
visits every candidate pair exactly once.

The final predicate computes the horizontal and vertical edge gaps and compares
their squared Euclidean distance with `spacing²`. Its intermediate arithmetic
is 64-bit, so valid 32-bit coordinates do not overflow the calculation.

### Optimized checking pipelines

The two-pass path first counts violations per rectangle, scans the counts, and
then writes into an exactly sized output. It evaluates each candidate twice but
keeps output memory predictable.

The warp-append path evaluates each candidate once. A warp ballot groups all
violating lanes at the current traversal position, and one lane reserves a
contiguous output range with a single global atomic. It uses a 32-bit counter
when the candidate capacity fits and otherwise uses 64 bits.

For the reference input:

| Workspace | Size |
|---|---:|
| GPU index-construction scratch | 43.989 MiB |
| Two-pass checker | 20.530 MiB |
| Warp-append checker/capacity | 27.380 MiB |

Warp-append trades extra output capacity for one traversal. On dense or very
coarse grids, candidate capacity can approach quadratic size and exhaust device
memory even when exact-size two-pass output would fit. Use `checkGpu()` for the
two-pass path when predictable output allocation matters more than comparing
both algorithms.

### Naive CUDA baseline

The optional baseline gives each thread one rectangle, compares it with every
later rectangle, and performs one global atomic append for every violation. It
does not read the spatial grid and intentionally omits spatial pruning, scans,
warp aggregation, and shared-memory tiling. It is useful for showing the
algorithmic value of the index, not for large default inputs.

The one-million-rectangle input contains nearly 500 billion pairs per
repetition. Start with a smaller input:

```bash
./build/cudrc-mini 10000 5 10 16 42 --naive
```

For that input, the naive kernel evaluated all 49,995,000 pairs in 2.626 ms.
Warp-append evaluated 35,511 spatial candidates in 0.026 ms, a 99.68x
checker-level speedup, and both returned the same 6,758 violations. The complete
small-input totals were 4.285 ms for naive and 1.675 ms for warp-append; fixed
index-construction overhead dominates more strongly at this size.

## Code map

| Path | Responsibility |
|---|---|
| `include/gpu_drc/types.hpp` | Rectangles, violations, grid storage, exact predicate |
| `include/gpu_drc/spatial_query.hpp` | Shared CPU/GPU candidate traversal |
| `src/geometry.cpp` | Layout generation, CPU grid construction, brute-force oracle |
| `src/cpu_checker.cpp` | Serial and multithreaded CPU checking |
| `src/gpu_grid_builder.cu` | Device-grid ownership and index-build orchestration |
| `src/gpu_grid_kernels.cu` | Cell assignment, offset, gather, and candidate-count kernels |
| `src/gpu_checker.cu` | Two-pass, warp-append, and naive pipeline orchestration |
| `src/gpu_checker_kernels.cu` | Violation-count, write, append, and all-pairs kernels |
| `src/main.cpp` | Benchmark, validation, and reporting |
| `tests/` | CPU predicate/grid tests and physical-GPU pipeline tests |

The public `Layout` overloads construct the index on the GPU. Overloads that
accept an existing `SpatialGrid` remain available for applications that already
own a prepared host grid.

## Build

Requirements:

- CMake 3.24 or newer
- A C++17 compiler
- NVIDIA CUDA Toolkit
- An NVIDIA GPU and driver for execution

The project targets compute capability 7.5 by default for the GTX 1650 Ti.
Override `CMAKE_CUDA_ARCHITECTURES` for another GPU.

```bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DCUDA_ALLOW_UNSUPPORTED_COMPILER=ON
cmake --build build --parallel
```

Omit `CUDA_ALLOW_UNSUPPORTED_COMPILER` when the installed CUDA toolkit supports
the selected host compiler.

## Test

```bash
ctest --test-dir build --output-on-failure
```

The GPU test is reported as skipped when no usable CUDA device is visible. On a
GPU, it compares both independently built grids and all three CUDA checkers with
a quadratic oracle over small layouts. Coverage includes:

- touching, overlap, exact-boundary, diagonal-distance, and overflow cases;
- invalid geometry and argument rejection;
- empty violation output and a one-rectangle zero-capacity grid;
- long runs of empty grid cells;
- dense output spanning many CUDA blocks;
- deterministic randomized input.

Optional CUDA checking:

```bash
compute-sanitizer --tool memcheck --error-exitcode 99 \
    ./build/cudrc_gpu_tests
compute-sanitizer --tool racecheck --error-exitcode 99 \
    ./build/cudrc_gpu_tests
```

## Run and profile

```text
./build/cudrc-mini [rectangle_count] [spacing] [repetitions] [threads] [seed] [--naive]
```

Defaults are one million rectangles, spacing 5, 20 CUDA repetitions, up to 16
CPU threads, and seed 42.

Nsight Systems gives the clearest end-to-end view:

```bash
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    -o cudrc_timeline \
    ./build/cudrc-mini 1000000 5 1 16 42
```

Nsight Compute can inspect individual kernels when hardware-counter permission
is enabled on the host:

```bash
ncu --set full --kernel-name regex:countViolations --launch-count 1 \
    -o cudrc_count \
    ./build/cudrc-mini 1000000 5 1 16 42

ncu --set full --kernel-name regex:appendViolations --launch-count 1 \
    -o cudrc_append \
    ./build/cudrc-mini 1000000 5 1 16 42

ncu --set full --kernel-name regex:computeCellKeys --launch-count 1 \
    -o cudrc_index_keys \
    ./build/cudrc-mini 1000000 5 1 16 42

ncu --set full --kernel-name regex:naiveAllPairs --launch-count 1 \
    -o cudrc_naive \
    ./build/cudrc-mini 10000 5 1 16 42 --naive
```

## Limitations

- One layer, one minimum-spacing rule, and axis-aligned rectangles only.
- The global maximum extent determines cell size; one very large rectangle can
  make the grid too coarse. Adaptive or hierarchical indexing would better fit
  highly heterogeneous real layouts.
- The current implementation selects CUDA device 0 and supports at most
  `2^32 - 1` rectangles; the cell count must be smaller than `2^32`.
- Dense layouts can make candidate and output memory quadratic.
- Reference timings depend on the generated input distribution and system power
  state; benchmark representative production layouts before drawing broader
  conclusions.

## References

- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [CUB `DeviceRadixSort`](https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceRadixSort.html)
- [CUB `DeviceScan`](https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceScan.html)
- [CUB `DeviceReduce`](https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceReduce.html)
- [RayJoin: Fast and Precise Spatial Join (ICS 2024)](https://gengl.me/public/publications/ics24.pdf)
- [GPU Accelerated Similarity Self-Join for Multi-Dimensional Data](https://arxiv.org/abs/1809.09930)
- [CUDA Design Rule Checking (Espenshade and Romero, 2008)](https://halogenica.net/bin/tools/cuda-design-rule-checking/CUDA_DRC_Paper.pdf)

Released under the [MIT License](LICENSE).
