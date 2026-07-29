# cuDRC-mini

cuDRC-mini is a focused C++17/CUDA example of minimum-spacing verification for
axis-aligned layout rectangles. It is a geometry and parallel-algorithm project,
not a replacement for a production design-rule checker: it supports one layer,
one rule, rectangles, and generated input.

The project keeps the correctness-critical candidate traversal and distance
predicate shared between CPU and GPU code. A quadratic checker remains as an
independent oracle for small tests, while the benchmark exercises exact-size
count/scan/write and one-pass warp-aggregated output compaction.

## Result

Measured July 29, 2026 on an AMD Ryzen 7 4800H and an AC-powered NVIDIA GeForce
GTX 1650 Ti using GCC 16.1.1 and CUDA 13.3. The input contained one million
deterministic rectangles, spacing 5, seed 42, and 50 GPU repetitions. The GPU
reached P0 with a 1890 MHz SM clock and 6000 MHz memory. The NVIDIA driver
version was not retained, so these results are historical reference data rather
than a fully reproducible hardware report:

| Implementation | Time |
|---|---:|
| Spatial-index construction | 99.756 ms |
| C++ spatial check, 1 thread | 98.284 ms |
| C++ spatial check, 16 threads | 20.905 ms |
| GPU host staging | 2.857 ms |
| GPU upload | 4.959 ms |
| CUDA count/scan/write | 1.611 ms |
| CUDA warp-append | 1.342 ms |
| Two-pass staged pipeline | 10.254 ms |
| Warp-append staged pipeline | 9.995 ms |

All implementations returned the same 688,539 violation pairs. The 3×3 spatial
traversal reduces 499,999,500,000 possible pairs to 3,588,725 candidates; the
older broad traversal checked 4,859,330. Division-free traversal and vector
loads reduce the historical 2.960 ms two-pass result to 1.611 ms. Evaluating
candidates once with warp-aggregated append reaches 1.342 ms, 1.20x faster than
the optimized two-pass path and 2.21x faster than the historical baseline.

These are reference measurements, not portable promises. On battery, the same
machine enforced a 15 W ceiling and produced 9.799 ms two-pass and 7.630 ms
warp-append results, demonstrating why power state must accompany GPU
benchmarks. GPU timing excludes one-time CUDA initialization and allocation.
The staged pipeline includes host copies into pinned staging buffers,
host-to-device copies, checking, and result download. It excludes allocation,
spatial-index construction, and result sorting.

## Design

1. A CPU-built uniform grid assigns each rectangle center to one cell.
2. A counting pass creates cell offsets and a permutation of original IDs.
3. Rectangles are gathered once into contiguous cell order. The prepared grid
   owns `cell_offsets`, ordered rectangles, retained cell coordinates, and
   their original IDs.
4. CPU and GPU checkers use the same candidate traversal and exact predicate.
5. The benchmark compares two GPU compaction pipelines over one uploaded grid:
   exact-size count/scan/write and one-pass warp-aggregated append.

Each ordered rectangle retains the cell coordinates computed during grid
construction. Candidate traversal inspects that cell and its eight neighbors;
the cell-size invariant proves that cells two positions apart cannot violate.
The cell size is the maximum rectangle extent plus the indexed spacing.
Retaining the assignment avoids coordinate division in both GPU passes.
Ordered pairs (`second > first`) prevent duplicates, and the exact predicate
uses 64-bit intermediate arithmetic. Rectangles are 16-byte aligned and loaded
explicitly as four-coordinate vectors on the device.

The two-pass pipeline evaluates candidates twice but allocates only the exact
violation output. The one-pass pipeline computes a geometry-free upper bound
from cell occupancies, evaluates each candidate once, and uses a warp ballot so
one lane reserves space for all violating lanes with one atomic. It selects a
faster 32-bit counter when the candidate capacity fits and otherwise falls back
to 64 bits.

This trades additional output capacity for less traversal and geometry traffic.
On dense or very coarse grids, candidate capacity can approach quadratic size
and the append allocation can exhaust device memory even when the exact-size
two-pass path would fit. Use `checkGpu()` when predictable output allocation is
more important than comparing both pipelines.

Both outputs are canonicalized, sorted, and checked for exact equality. The
compatibility `checkGpu()` API retains the exact-size two-pass behavior; the
command-line benchmark uses `compareGpuPipelines()`.

The prepared representation intentionally duplicates rectangle storage while
the source `Layout` remains alive. A caller that does not need the brute-force
oracle can release the source layout after building the grid.

The global maximum extent is also a limitation: a single very large rectangle
can make the grid coarse. An adaptive grid or a hierarchy would be a better fit
for highly heterogeneous real layouts.

## Repository layout

| Path | Purpose |
|---|---|
| `include/gpu_drc/` | Public geometry, grid, CPU, and GPU interfaces |
| `src/` | Grid construction, CPU checker, CUDA pipelines, and benchmark CLI |
| `tests/` | CPU and optional GPU correctness tests |
| `CMakeLists.txt` | C++17/CUDA build and CTest configuration |

## Build

Requirements are CMake 3.24+, a C++17 compiler, the CUDA toolkit, and an NVIDIA
GPU for CUDA execution. This checkout targets compute capability 7.5 by default;
override it for another device.

```bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DCUDA_ALLOW_UNSUPPORTED_COMPILER=ON
cmake --build build --parallel
```

Omit `CUDA_ALLOW_UNSUPPORTED_COMPILER` when NVIDIA supports the selected host
compiler.

## Test

```bash
ctest --test-dir build --output-on-failure
```

CPU geometry and grid tests run without a GPU device, although the CUDA toolkit
is still required to configure this build. The GPU test is reported as skipped
when no usable CUDA device is present. Both GPU pipelines compare their spatial
result against a quadratic oracle on small inputs. Predicate coverage includes
touching, exact-boundary, diagonal-distance, overlap, invalid-geometry, and
extreme-coordinate overflow cases. GPU coverage includes empty output,
zero-capacity, and dense cross-block compaction cases.

Optional CUDA memory checking:

```bash
compute-sanitizer --tool memcheck --error-exitcode 99 \
    ./build/cudrc_gpu_tests
compute-sanitizer --tool racecheck --error-exitcode 99 \
    ./build/cudrc_gpu_tests
```

## Benchmark and profile

```bash
./build/cudrc-mini 1000000 5 20 16 42
```

Arguments are rectangle count, minimum spacing, GPU repetitions, CPU threads,
and random seed. The report prints two-pass and warp-append compute time, their
speed ratio, and each pipeline's temporary device workspace.

```bash
nsys profile --trace=cuda,osrt --stats=true \
    -o cudrc_timeline \
    ./build/cudrc-mini 1000000 5 1 16 42

ncu --set full \
    --kernel-name regex:countViolations \
    --launch-count 1 \
    -o cudrc_count \
    ./build/cudrc-mini 1000000 5 1 16 42

ncu --set full \
    --kernel-name regex:appendViolations \
    --launch-count 1 \
    -o cudrc_append \
    ./build/cudrc-mini 1000000 5 1 16 42
```

The current reference traversal has only 3.59 candidates per rectangle, so
shared-memory neighborhood tiling was not added without a denser real-layout
benchmark to justify its synchronization and staging overhead.

## References

- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [CUB `DeviceScan`](https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceScan.html)
- [RayJoin: Fast and Precise Spatial Join (ICS 2024)](https://gengl.me/public/publications/ics24.pdf)
- [GPU Accelerated Similarity Self-Join for Multi-Dimensional Data](https://arxiv.org/abs/1809.09930)
- [CUDA Design Rule Checking paper (Espenshade and Romero, 2008)](https://halogenica.net/bin/tools/cuda-design-rule-checking/CUDA_DRC_Paper.pdf)
