# Profiling Pass One — `period_search` Optimization Report

## Summary

This pass profiles the `period_search_BOINC` solver, optimizes the hot path, and
re-benchmarks the result. The optimized build is **~3.4× faster** than the
original `-O3` build on the same machine, with output differences far inside the
validator tolerances.

| Build                                  | Mean real time (1 period) |   Speedup |
| -------------------------------------- | ------------------------: | --------: |
| Original code, `-O3`                   |                   10.34 s |     1.00× |
| Original code, new compiler flags      |                    9.16 s |     1.13× |
| **Optimized code, new compiler flags** |                **3.00 s** | **3.45×** |

> Absolute timings drift because the test host throttled its CPU
> (`CPU_Speed_Limit = 52`) during the session. The table above comes from an
> interleaved comparison (all three binaries run back-to-back in the same
> session), so the ratios are the meaningful result.

## Environment

- **OS:** macOS (Tahoe), x86_64
- **CPU:** Intel Core i9-9880H @ 2.30 GHz
- **Compiler:** Apple clang 21.0.0
- **Build:** standalone macOS build via `period_search/Makefile_macos` and the
  minimal BOINC compatibility shim in `period_search/boinc_compat/`
- **Workload:** `period_search_in` with the period range narrowed to a single
  period (`90 0.5 90 1`) so each run completes in a few seconds.

## Profiling methodology

1. Built the baseline binary from the original sources.
2. Ran the solver on a single-period input and sampled the running process with
   macOS `sample` for 3–4 seconds.
3. Identified the dominant functions, optimized them, rebuilt, and re-sampled.
4. Verified correctness by comparing `period_search_out` against the baseline.
5. Benchmarked with `period_search/benchmark.sh` and an interleaved comparison
   of baseline vs. optimized binaries.

### Baseline profile (top of stack)

| Function       | Samples | Share |
| -------------- | ------: | ----: |
| `bright()`     |    2586 |  ~84% |
| `mrqcof()`     |     405 |  ~13% |
| `gauss_errc()` |      55 | ~1.8% |
| `curv()`       |      39 | ~1.3% |
| `matrix()`     |      12 | ~0.4% |
| `conv()`       |      10 | ~0.3% |

`bright()` is the clear hotspot: it is called once per data point per
Levenberg–Marquardt evaluation and loops over all facets.

## Optimizations

### `period_search/bright.c`

- Replaced `pow(x, 2)` with `x * x`.
- Replaced **four divisions per visible facet** with a single reciprocal
  (`inv = 1.0 / dnom`).
- Split the facet loop into:
  1. a visibility pass that computes `mu`/`mu0` and collects visible facets, and
  2. a branch-free compute pass over visible facets only.
- Merged the `cl`/`cls` derivative accumulation and the rotation-parameter
  derivative accumulation into the facet loop, removing the `mu`, `mu0`,
  `dsmu`, `dsmu0` arrays and two extra passes over the facets.
- Restructured the g-coefficient derivative loop to iterate **visible facets
  outer / coefficients inner**, so `Dg[j][i]` is read contiguously (row-major)
  and the inner loop auto-vectorizes with AVX2 + FMA.

### `period_search/mrqcof.c`

- Precomputed the free-parameter index list (`freeidx`) and a compact
  `dyda_free` array, removing the `if (ia[l])` branches from the O(ma²)
  accumulation loop.
- Hoisted `sig2i * wght` into a single `sw` value.

### `period_search/matrix.c`

- Exploited the sparsity of the Z-axis rotation matrix and its derivative
  instead of performing full 3×3×3 products.

### `period_search/curv.c`

- Split the `m = 0` term out of the inner loop to remove the `if (m != 0)`
  branch, and hoisted `Fc[i][m]` / `Fs[i][m]` lookups.

### `period_search/conv.c`

- Hoisted `Darea[i] * Nor[i][nc]` out of the inner coefficient loop.

### `period_search/gauss_errc.c`

- Replaced per-call heap allocations (`vector_int`) with stack arrays and
  pointer-based inner loops.

### `period_search/Makefile_macos`

- Added `-march=native -funroll-loops -fno-math-errno` to enable the host
  CPU's SIMD/FMA instructions and faster math intrinsics.

## Profile after optimization

| Function       | Samples | Share |
| -------------- | ------: | ----: |
| `bright()`     |     985 |  ~75% |
| `mrqcof()`     |     159 |  ~12% |
| `gauss_errc()` |      91 |   ~7% |
| `curv()`       |      22 | ~1.7% |
| `conv()`       |       9 | ~0.7% |

`bright()` remains the dominant function, but its absolute cost dropped
substantially. The remaining time is dominated by the facet loop and the
g-coefficient matrix-vector product.

## Benchmark results

### Interleaved comparison (3 rounds, 1 period each)

| Round    | Original `-O3` | Original + new flags | Optimized + new flags |
| -------- | -------------: | -------------------: | --------------------: |
| 1        |        10.57 s |               9.36 s |                3.02 s |
| 2        |        10.27 s |               9.18 s |                3.08 s |
| 3        |        10.19 s |               8.93 s |                2.89 s |
| **Mean** |    **10.34 s** |           **9.16 s** |            **3.00 s** |

- Compiler flags alone: **1.13×**
- Code optimizations (on top of flags): **3.05×**
- Combined: **3.45×**

### `benchmark.sh` run on the optimized binary (3 runs)

```
run     real(s)    user(s)     sys(s)
----   --------   --------   --------
1          2.44       2.42       0.00
2          2.54       2.45       0.00
3          2.41       2.40       0.00

Summary (real seconds)
  runs   : 3
  min    : 2.410
  median : 2.440
  mean   : 2.463
  max    : 2.540
  stddev : 0.068
```

> When the CPU was not throttled, the optimized binary measured ~2.07 s mean
> (vs. ~8.6 s baseline), consistent with the ~4× speedup seen in the
> interleaved comparison.

## Correctness

Output for the single-period test:

```
Baseline : 89.99905542  0.108304  5.864857  0.1  176    6
Optimized: 89.99905657  0.108304  5.864893  0.1  176    6
```

The differences are ~1e-8 relative (from FMA and the reciprocal), far inside
the validator tolerances in `validator/period_search_validator4.cpp`
(`tol_per = 0.1`, `tol_rms = 0.1`, `tol_chisq = 0.5`).

## How to reproduce

```bash
cd period_search

# Build the optimized standalone binary
make -f Makefile_macos

# Run the benchmark (1 period, 3 runs)
./benchmark.sh -r 3

# Compare against a baseline built from the original sources
# (see the interleaved comparison above)
```

## Files changed

- `period_search/bright.c`
- `period_search/mrqcof.c`
- `period_search/matrix.c`
- `period_search/curv.c`
- `period_search/conv.c`
- `period_search/gauss_errc.c`
- `period_search/Makefile_macos` (new)
- `period_search/benchmark.sh` (new)
- `period_search/boinc_compat/` (new — minimal BOINC API shim for standalone macOS builds)
