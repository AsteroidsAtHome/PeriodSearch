# Profiling Pass Three — `period_search` Solver & Data-Layout Report

## Summary

Pass three targets the work that remained after the pass-two SIMD effort: the
linear solve in `gauss_errc()`, the O(ma²) normal-equation accumulation in
`mrqcof()`, and the memory footprint of the g-coefficient derivative matrix
`Dg`. The optimized build is **~4.4× faster** than the original `-O3` build and
**~1.13× faster** than the pass-two build, with byte-identical output on the
single-period test.

| Build                            | Mean real time (1 period) | Speedup vs. original |
| -------------------------------- | ------------------------: | -------------------: |
| Original code, `-O3`             |                    7.39 s |                1.00× |
| Pass two (AVX2/FMA)              |                    1.92 s |                3.85× |
| **Pass three (solver + layout)** |                **1.69 s** |            **4.37×** |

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
  period (`90 0.5 90 1`), degree/order `6 6` (so `ng = (Lmax+1)²−1 = 48`
  g-coefficients).

## Profiling findings (start of pass three)

Sampling the pass-two binary with macOS `sample` confirmed the remaining hot
spots:

| Function       | Samples | Share |
| -------------- | ------: | ----: |
| `bright()`     |     707 |  ~70% |
| `mrqcof()`     |     153 |  ~15% |
| `gauss_errc()` |      92 |   ~9% |
| `curv()`       |      22 |   ~2% |
| `exp()`        |      21 |   ~2% |
| `conv()`       |       7 | ~0.7% |

A line-level breakdown inside `bright()` showed the g-coefficient derivative
product (`dyda[i] += dbrj * Dg[j][i]`, lines 200–210) alone accounted for ~45%
of total runtime. It is bandwidth-bound on `Dg`, which was stored with a
201-double row stride (`MAX_N_PAR+1`) even though only `ng ≈ 48` columns are
ever used.

## Optimizations

### `period_search/gauss_errc.c`

- Replaced the **full-pivot Gauss-Jordan** elimination (O(n³) elimination plus
  an O(n³/2) branchy full-matrix pivot search) with a **scaled partial-pivot LU
  decomposition + forward/back substitution** (O(n³/3) work, no full-matrix
  pivot search).
- The matrix is the diagonal-boosted Levenberg–Marquardt Hessian, which is well
  conditioned, so partial pivoting is sufficient.
- Kept the original error semantics (`1` = singular, `2` = zero pivot,
  `0` = success) and stack-allocated scratch arrays (no heap, no `exit()`).
- Safe because the caller (`mrqmin`) fully overwrites the matrix on the next
  `mrqcof` call, so leaving it in LU-factored form is harmless.
- Effect: `gauss_errc` samples dropped from **92 → 25** across the pass.

### `period_search/mrqcof.c`

- **AVX2-vectorized the O(ma²) alpha accumulation** inner loop
  (`alpha[j+1][k+1] += wt * dyda_free[k]`), which reads a contiguous alpha row
  and a contiguous derivative row; scalar remainder handles the tail.
- **Compacted the per-point derivative storage to free parameters only**
  (`dytemp[jp][j] = dyda[freeidx[j]]`), removing the gather that previously
  copied free entries before the accumulation and shrinking the hot row.
- Compacted `dave` to free parameters and precomputed the size-scale parameter
  slot (`scale_slot`) so the relative-lightcurve correction and the explicit
  zeroing of the scale derivative operate on the compact layout.

### `period_search/constants.h`, `globals.h`, `period_search_BOINC.cpp`

- Added `MAX_G_PAR = (MAX_LM+1)²` and shrank the `Dg` row stride from
  `MAX_N_PAR+1` (201) to `MAX_G_PAR+1` (122). `Dg` is only ever indexed up to
  `ng ≤ (Lmax+1)²−1 ≤ 120` (in `curv`, `bright`, and `conv`), so this is safe.
- This cuts both the `curv()` write traffic and the `bright()` read footprint
  of `Dg`, improving cache utilization for the dominant g-coefficient product.

## Experiments tried and reverted

- **Blocked, register-resident g-coefficient product in `bright()`** (outer loop
  over coefficient chunks of 4, inner loop over visible facets, accumulator held
  in a vector register): **slower**, reverted. It removed the per-facet
  load/store of `dyda[]`, but `dyda` already fits in L1, while the
  coefficient-outer order broke the sequential prefetch of `Dg` rows. The
  pass-two contiguous facet-outer form is kept.

## Profile after pass three

| Function       | Samples | Share |
| -------------- | ------: | ----: |
| `bright()`     |     718 |  ~75% |
| `mrqcof()`     |     176 |  ~18% |
| `curv()`       |      25 | ~2.6% |
| `gauss_errc()` |      25 | ~2.6% |
| `exp()`        |      12 | ~1.3% |

`gauss_errc` is no longer a significant cost. `bright()` remains dominant; its
g-coefficient product is now near the memory/compute roofline for the required
`nvis × ng` multiply-adds, so further gains there would require reducing the
work itself rather than reordering it.

## Benchmark results

### Interleaved comparison (3 rounds, 1 period each)

| Round    | Original `-O3` |   Pass two | Pass three |
| -------- | -------------: | ---------: | ---------: |
| 1        |         7.42 s |     2.09 s |     1.78 s |
| 2        |         7.32 s |     1.81 s |     1.59 s |
| 3        |         7.42 s |     1.85 s |     1.71 s |
| **Mean** |     **7.39 s** | **1.92 s** | **1.69 s** |

- Pass three vs. original: **4.37×**
- Pass three vs. pass two: **1.13×**

### `benchmark.sh` run on the pass-three binary (1 warmup + 3 runs)

```
run     real(s)    user(s)     sys(s)
----   --------   --------   --------
1          1.61       1.60       0.00
2          1.64       1.62       0.00
3          1.63       1.62       0.00

Summary (real seconds)
  runs   : 3
  min    : 1.610
  median : 1.630
  mean   : 1.627
  max    : 1.640
  stddev : 0.015
```

## Correctness

Output for the single-period test:

```
Pass two  : 89.99905657  0.108304  5.864893  0.1  176    6
Pass three: 89.99905657  0.108304  5.864893  0.1  176    6
```

The output is **identical** to pass two (and ~1e-8 relative from the original
baseline), far inside the validator tolerances in
`validator/period_search_validator4.cpp` (`tol_per = 0.1`, `tol_rms = 0.1`,
`tol_chisq = 0.5`). The LU solve and the compact `Dg` layout did not change the
converged result.

## How to reproduce

```bash
cd period_search

# Build the pass-three standalone binary
make -f Makefile_macos

# Run the benchmark (1 period, 1 warmup + 3 runs)
./benchmark.sh -w 1 -r 3
```

## Files changed in pass three

- `period_search/gauss_errc.c` — scaled partial-pivot LU solve replacing
  full-pivot Gauss-Jordan
- `period_search/mrqcof.c` — AVX2 alpha accumulation, compact free-parameter
  `dytemp`/`dave`, `scale_slot` handling
- `period_search/constants.h` — add `MAX_G_PAR`
- `period_search/globals.h` — compact `Dg` row stride
- `period_search/period_search_BOINC.cpp` — compact `Dg` definition
- `period_search/bright.c` — retained pass-two loops (blocked variant tried and
  reverted; comment documents the experiment)
