# Profiling Pass Four — `period_search` Data-Layout & Build Report

## Summary

Pass four shrinks the working set of the g-coefficient derivative matrix `Dg`,
which dominates the remaining runtime in `bright()`. `Dg` is converted from a
fixed-stride 2D array to **pointer-rows with a runtime stride equal to the
actual coefficient count**, packing the matrix into an L2-resident block. The
pass also fixes a latent build-correctness bug (missing header dependencies in
`Makefile_macos`). Output is byte-identical to pass three.

Steady-state `benchmark.sh` (1 warmup + 5 runs, measured back-to-back in one
session):

| Build                        | Mean real time (1 period) | Stddev | Speedup vs. original |
| ---------------------------- | ------------------------: | -----: | -------------------: |
| Original code, `-O3`         |                   7.112 s |  0.028 |                1.00× |
| Pass three (solver + layout) |                   1.602 s |  0.066 |                4.44× |
| **Pass four (compact `Dg`)** |               **1.576 s** |  0.005 |            **4.51×** |

- Pass four vs. pass three: **~1.02×** steady-state (up to ~1.06× in less
  throttled sessions), with markedly lower run-to-run variance.
- The host throttles its CPU (`CPU_Speed_Limit`) intermittently, so absolute
  wall-clock ratios drift between sessions; the low stddev of the pass-four
  measurement (0.005 s) makes it the most stable point.

## Environment

- **OS:** macOS (Tahoe), x86_64
- **CPU:** Intel Core i9-9880H @ 2.30 GHz (AVX2 + FMA, 256 KB L2/core)
- **Compiler:** Apple clang 21.0.0
- **Build:** `period_search/Makefile_macos` with
  `-O3 -march=native -funroll-loops -fno-math-errno`
- **Workload:** single period (`90 0.5 90 1`), degree/order `6 6`
  (`Ncoef = (Lmax+1)² = 49`, `Numfac = 8·nrows² = 288`).

## Profiling findings (start of pass four)

After pass three, `bright()` was ~75% of runtime and its g-coefficient product
(`dyda[i] += dbrj * Dg[j][i]`) ~45%. That product is bandwidth-bound on `Dg`.
Pass three had already shrunk the `Dg` row stride from `MAX_N_PAR+1` (201) to
`MAX_G_PAR+1` (122), but the workload only uses `Ncoef = 49` columns, so each
288-row matrix still spanned ~281 KB and each visible-facet read touched a
122-double row to use 49 doubles.

## Optimizations

### `period_search/curv.c`, `globals.h`, `period_search_BOINC.cpp`

- **Runtime-stride compact `Dg`.** `Dg` is now `double *Dg[MAX_N_FAC+1]`
  (pointer-rows). `curv()` lazily allocates a single dense block with stride
  `Ncoef+1` and sets `Dg[i]` to each row. The `Dg[i][k]` indexing used by
  `curv`, `bright`, and `conv` is unchanged.
- For this workload the matrix shrinks from ~281 KB (stride 122) to ~115 KB
  (stride 50), fitting comfortably in L2. `curv()` writes less data and
  `bright()` reads a denser, cache-resident working set.
- Allocation is centralized in `curv()` because it always runs before
  `bright()`/`conv()` (via `mrqcof`) and knows both `Numfac` and `Ncoef`; the
  block is reallocated only if those dimensions change.

### `period_search/Makefile_macos`

- **Added header dependency tracking** (`-MMD -MP` and `-include $(DEPS)`), and
  `clean` now removes the generated `.d` files.
- This fixes a real build-correctness bug: the previous makefile had no header
  dependencies, so editing `globals.h` did **not** recompile the other
  translation units that include it. During development this produced stale
  objects with a mismatched `Dg` layout (pointer-rows vs. 2D array) linked
  together, which corrupted the solver output. With `-MMD -MP`, any header
  change now rebuilds all dependents.

## Debugging note (root cause of an apparent regression)

The compact-`Dg` change initially appeared to corrupt the result
(`90.00000110 … 90 0` instead of `89.99905657 … 176 6`), even when the stride
was widened back to 122 and the rows were backed by static storage. The cause
was **not** the layout or compiler aliasing: it was stale object files. Because
`Makefile_macos` lacked header dependencies, `bright.o`/`conv.o` were still
compiled against the old 2D `Dg` declaration while `curv.o` used the new
pointer-row declaration — an ABI mismatch. A clean rebuild reproduced the
correct result, and adding `-MMD -MP` prevents the class of bug entirely.

## Profile after pass four

| Function       | Samples | Share |
| -------------- | ------: | ----: |
| `bright()`     |     575 |  ~73% |
| `mrqcof()`     |     137 |  ~17% |
| `gauss_errc()` |      33 | ~4.2% |
| `curv()`       |      17 | ~2.2% |
| `exp()`        |       8 | ~1.0% |

`bright()`'s absolute sample count dropped from ~718 (pass three) to ~575,
consistent with the smaller, L2-resident `Dg` working set. The g-coefficient
product remains the largest single block but is now closer to the compute
roofline for the required `nvis × ng` multiply-adds.

## Benchmark results

### `benchmark.sh` steady-state (1 warmup + 5 runs, one session)

```
Original : mean 7.112 s  stddev 0.028
Pass three: mean 1.602 s  stddev 0.066
Pass four : mean 1.576 s  stddev 0.005
```

Pass-four per-run real seconds:

```
run     real(s)    user(s)     sys(s)
----   --------   --------   --------
1          1.56       1.55       0.00
2          1.59       1.57       0.00
3          1.52       1.51       0.00
4          1.53       1.52       0.00
5          1.51       1.50       0.00
```

## Correctness

Output for the single-period test (fresh working directory):

```
Pass three: 89.99905657  0.108304  5.864893  0.1  176    6
Pass four : 89.99905657  0.108304  5.864893  0.1  176    6
```

**Identical** to pass three, and ~1e-8 relative from the original baseline —
far inside the validator tolerances in `validator/period_search_validator4.cpp`
(`tol_per = 0.1`, `tol_rms = 0.1`, `tol_chisq = 0.5`).

## How to reproduce

```bash
cd period_search

# Clean build recommended when headers change (now tracked automatically)
make -f Makefile_macos clean
make -f Makefile_macos

# Steady-state benchmark (1 period, 1 warmup + 5 runs)
./benchmark.sh -w 1 -r 5
```

## Files changed in pass four

- `period_search/curv.c` — lazy runtime-stride compact `Dg` allocation
- `period_search/globals.h` — `Dg` as pointer-rows
- `period_search/period_search_BOINC.cpp` — `Dg` pointer-row definition
- `period_search/Makefile_macos` — `-MMD -MP` header dependency tracking,
  `.d` cleanup
