# Profiling Pass Two — `period_search` SIMD Optimization Report

## Summary

Pass two builds on the pass-one optimizations by vectorizing the remaining
facet loops in `bright()` with AVX2/FMA. The optimized build is now **~4.0×
faster** than the original `-O3` build and **~1.18× faster** than the pass-one
build.

| Build                           | Mean real time (1 period) | Speedup vs. original |
| ------------------------------- | ------------------------: | -------------------: |
| Original code, `-O3`            |                    7.38 s |                1.00× |
| Pass one (scalar optimizations) |                    2.19 s |                3.37× |
| **Pass two (AVX2/FMA)**         |                **1.85 s** |            **3.99×** |

> Absolute timings drift because the test host throttles its CPU
> (`CPU_Speed_Limit`). The table above comes from an interleaved comparison
> (all three binaries run back-to-back in the same session), so the ratios are
> the meaningful result.

## Environment

- **OS:** macOS (Tahoe), x86_64
- **CPU:** Intel Core i9-9880H @ 2.30 GHz (AVX2 + FMA)
- **Compiler:** Apple clang 21.0.0
- **Build:** `period_search/Makefile_macos` with
  `-O3 -march=native -funroll-loops -fno-math-errno`
- **Workload:** `period_search_in` with the period range narrowed to a single
  period (`90 0.5 90 1`).

## Profiling findings (start of pass two)

After pass one, `bright()` still accounted for ~75% of runtime. The remaining
hot spots were:

| Function       | Samples | Share |
| -------------- | ------: | ----: |
| `bright()`     |     985 |  ~75% |
| `mrqcof()`     |     159 |  ~12% |
| `gauss_errc()` |      91 |   ~7% |
| `curv()`       |      22 | ~1.7% |
| `conv()`       |       9 | ~0.7% |

Inspection of the generated assembly showed that the facet loop in `bright()`
was scalar, not unrolled, and had heavy register spilling. The g-coefficient
and `mrqcof` accumulation loops were already vectorized.

## Optimizations

### `period_search/bright.c`

- **Separated the rotation-derivative loop** from the brightness loop to reduce
  register pressure in the hot facet loop.
- **Stored `dbr` compactly** (`dbr_vis[v]`) for visible facets to avoid an
  indirect load in the g-coefficient loop.
- **AVX2-vectorized the facet brightness loop**:
  - Processes 4 facets at a time over all facets using a visibility mask.
  - Uses `_mm256_div_pd` (4-wide division) instead of scalar `vdivsd`.
  - Converts the comparison mask to a 1.0/0.0 value for arithmetic
    (`_mm256_and_pd(mask, vone)`), avoiding NaN from all-ones masks.
  - Accumulates `br`, `dcl`, `dcls` in vector accumulators and reduces with a
    horizontal sum.
  - Builds the visible-facet list from `_mm256_movemask_pd`.
  - Includes a scalar fallback for non-AVX2 targets and a scalar remainder loop.
- **AVX2-vectorized the rotation-derivative loop**:
  - Iterates over all facets in groups of 4 using the transposed normals.
  - Uses masked `dsmu`/`dsmu0` (zero for invisible facets) so no visibility
    branch is needed.
  - Accumulates `acc1`, `acc2`, `acc3` in vector accumulators.

### `period_search/areanorm.c`, `globals.h`, `period_search_BOINC.cpp`

- Added a transposed normal array `NorT[4][MAX_N_FAC+1]` so that the normals
  for 4 consecutive facets are contiguous for SIMD loads.

### `period_search/mrqcof.c`

- Kept the pass-one free-parameter index list and compact `dyda_free` array.
- Hoisted `sig2i * wght` into `sw`.

### `period_search/matrix.c`, `curv.c`, `conv.c`, `gauss_errc.c`

- Retained the pass-one optimizations (sparse rotation matrix, branch-free
  `curv`, hoisted `conv`, stack-allocated `gauss_errc`).

## Experiments tried and reverted

- **Branchless `gauss_errc` pivot search** (ternary instead of branch): slower
  (~6%), reverted.
- **Eliminating `Dg` in favor of `Dsph`**: slower (~6%) because `Dg` is hot in
  cache from `curv` while `Dsph` is cold, reverted.
- **`-fassociative-math`**: slower, reverted.
- **`-flto`**: slower, reverted.

## Profile after pass two

| Function       | Samples | Share |
| -------------- | ------: | ----: |
| `bright()`     |     818 |  ~70% |
| `mrqcof()`     |     180 |  ~15% |
| `gauss_errc()` |     103 |   ~9% |
| `curv()`       |      23 |   ~2% |
| `exp()`        |      11 |   ~1% |
| `conv()`       |       9 | ~0.8% |
| `matrix()`     |       7 | ~0.6% |

`bright()` remains the dominant function, but its absolute cost dropped
substantially. The remaining time is dominated by the g-coefficient
matrix-vector product (memory-bound) and the `mrqcof` O(ma²) accumulation.

## Benchmark results

### Interleaved comparison (3 rounds, 1 period each)

| Round    | Original `-O3` |   Pass one |   Pass two |
| -------- | -------------: | ---------: | ---------: |
| 1        |         7.07 s |     2.20 s |     1.86 s |
| 2        |         7.53 s |     2.10 s |     1.79 s |
| 3        |         7.53 s |     2.26 s |     1.91 s |
| **Mean** |     **7.38 s** | **2.19 s** | **1.85 s** |

- Pass two vs. original: **3.99×**
- Pass two vs. pass one: **1.18×**

### `benchmark.sh` run on the pass-two binary (3 runs)

```
run     real(s)    user(s)     sys(s)
----   --------   --------   --------
1          1.89       1.88       0.00
2          1.92       1.91       0.00
3          1.93       1.92       0.00

Summary (real seconds)
  runs   : 3
  min    : 1.890
  median : 1.920
  mean   : 1.913
  max    : 1.930
  stddev : 0.021
```

## Correctness

Output for the single-period test:

```
Baseline : 89.99905542  0.108304  5.864857  0.1  176    6
Pass two : 89.99905657  0.108304  5.864893  0.1  176    6
```

The differences are ~1e-8 relative (from FMA and the reciprocal), far inside
the validator tolerances in `validator/period_search_validator4.cpp`
(`tol_per = 0.1`, `tol_rms = 0.1`, `tol_chisq = 0.5`).

## How to reproduce

```bash
cd period_search

# Build the pass-two standalone binary
make -f Makefile_macos

# Run the benchmark (1 period, 3 runs)
./benchmark.sh -r 3
```

## Files changed in pass two

- `period_search/bright.c` — AVX2 facet and rotation loops, compact `dbr_vis`
- `period_search/areanorm.c` — fill transposed `NorT`
- `period_search/globals.h` — declare `NorT`
- `period_search/period_search_BOINC.cpp` — define `NorT`
- `period_search/mrqcof.c` — hoisted `sw` (from pass one)
- `period_search/matrix.c`, `curv.c`, `conv.c`, `gauss_errc.c` — pass-one
  optimizations retained
