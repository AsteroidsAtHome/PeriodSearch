/* Cholesky SPD fast path with Numerical Recipes Gauss-Jordan fallback */

#define SWAP(a,b) {temp=(a);(a)=(b);(b)=temp;}

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <immintrin.h>
#include "declarations.h"
#include "CalcStrategyFma.hpp"

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
static inline double hsum256_pd(const __m256d v)
{
	const __m128d lo = _mm256_castpd256_pd128(v);
	const __m128d hi = _mm256_extractf128_pd(v, 1);
	const __m128d s = _mm_add_pd(lo, hi);
	return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
/**
 * @brief Solves the LM normal equations A * x = b in-place (overwriting b).
 *
 * Fast path: stack-allocated SIMD Cholesky (L L^T) factorization (1/3 n^3 FLOPs,
 * zero heap allocations). Falls back automatically to stack-allocated SIMD
 * Gauss-Jordan elimination if A is not numerically SPD or exceeds CHOL_MAX.
 */
void CalcStrategyFma::gauss_errc(struct globals& gl_in, const int n, std::vector<double>& b, int& error)
{
	auto& a = gl_in.covar;

	// Fast path: stack-allocated AVX2+FMA Cholesky for SPD normal equations (n <= 128)
	constexpr int CHOL_MAX = 128;
	if (n > 0 && n <= CHOL_MAX)
	{
		alignas(64) double L[CHOL_MAX][CHOL_MAX];
		alignas(64) double y[CHOL_MAX];
		bool spd = true;

		for (int j = 0; j < n; j++)
		{
			const double* Lj = L[j];
			__m256d vsum = _mm256_setzero_pd();
			int k = 0;
			for (; k + 4 <= j; k += 4)
			{
				const __m256d vk = _mm256_load_pd(Lj + k);
				vsum = _mm256_fmadd_pd(vk, vk, vsum);
			}
			double sum = hsum256_pd(vsum);
			for (; k < j; k++)
				sum += Lj[k] * Lj[k];

			const double diag_sq = a[j][j] - sum;
			if (!(diag_sq > 1e-12 * a[j][j]) || !(a[j][j] > 0.0))
			{
				spd = false;
				break;
			}
			const double diag = std::sqrt(diag_sq);
			L[j][j] = diag;
			const double inv_diag = 1.0 / diag;

			// 4-row unrolled lower column update: L[i][j] = (a[i][j] - dot(L[i], L[j])) * inv_diag
			int i = j + 1;
			for (; i + 4 <= n; i += 4)
			{
				const double* Li0 = L[i];
				const double* Li1 = L[i + 1];
				const double* Li2 = L[i + 2];
				const double* Li3 = L[i + 3];
				__m256d s0 = _mm256_setzero_pd();
				__m256d s1 = _mm256_setzero_pd();
				__m256d s2 = _mm256_setzero_pd();
				__m256d s3 = _mm256_setzero_pd();

				int kk = 0;
				for (; kk + 4 <= j; kk += 4)
				{
					const __m256d vj = _mm256_load_pd(Lj + kk);
					s0 = _mm256_fmadd_pd(_mm256_load_pd(Li0 + kk), vj, s0);
					s1 = _mm256_fmadd_pd(_mm256_load_pd(Li1 + kk), vj, s1);
					s2 = _mm256_fmadd_pd(_mm256_load_pd(Li2 + kk), vj, s2);
					s3 = _mm256_fmadd_pd(_mm256_load_pd(Li3 + kk), vj, s3);
				}
				double d0 = hsum256_pd(s0);
				double d1 = hsum256_pd(s1);
				double d2 = hsum256_pd(s2);
				double d3 = hsum256_pd(s3);
				for (; kk < j; kk++)
				{
					const double vj = Lj[kk];
					d0 += Li0[kk] * vj;
					d1 += Li1[kk] * vj;
					d2 += Li2[kk] * vj;
					d3 += Li3[kk] * vj;
				}
				L[i][j] = (a[i][j] - d0) * inv_diag;
				L[i + 1][j] = (a[i + 1][j] - d1) * inv_diag;
				L[i + 2][j] = (a[i + 2][j] - d2) * inv_diag;
				L[i + 3][j] = (a[i + 3][j] - d3) * inv_diag;
			}
			for (; i < n; i++)
			{
				const double* Li = L[i];
				__m256d s0 = _mm256_setzero_pd();
				int kk = 0;
				for (; kk + 4 <= j; kk += 4)
					s0 = _mm256_fmadd_pd(_mm256_load_pd(Li + kk), _mm256_load_pd(Lj + kk), s0);
				double d0 = hsum256_pd(s0);
				for (; kk < j; kk++)
					d0 += Li[kk] * Lj[kk];
				L[i][j] = (a[i][j] - d0) * inv_diag;
			}
		}

		if (spd)
		{
			// Forward substitution: L * y = b
			for (int i = 0; i < n; i++)
			{
				const double* Li = L[i];
				__m256d vsum = _mm256_setzero_pd();
				int k = 0;
				for (; k + 4 <= i; k += 4)
					vsum = _mm256_fmadd_pd(_mm256_load_pd(Li + k), _mm256_load_pd(y + k), vsum);
				double sum = hsum256_pd(vsum);
				for (; k < i; k++)
					sum += Li[k] * y[k];
				y[i] = (b[i] - sum) / Li[i];
			}

			// Backward substitution: L^T * x = y (axpy form accesses L[i][0..i-1] with stride 1)
			for (int i = n - 1; i >= 0; i--)
			{
				const double xi = y[i] / L[i][i];
				y[i] = xi;
				const __m256d vxi = _mm256_set1_pd(xi);
				const double* Li = L[i];
				int k = 0;
				for (; k + 4 <= i; k += 4)
				{
					const __m256d vy = _mm256_load_pd(y + k);
					_mm256_store_pd(y + k, _mm256_fnmadd_pd(vxi, _mm256_load_pd(Li + k), vy));
				}
				for (; k < i; k++)
					y[k] -= xi * Li[k];
			}

			for (int i = 0; i < n; i++)
				b[i] = y[i];
			error = 0;
			return;
		}
	}

	// Fallback: stack-allocated SIMD Gauss-Jordan elimination (for non-SPD or n > CHOL_MAX)
	int i, icol = 0, irow = 0, j, k, l, ll;
	double big, dum, pivinv, temp;

	const int P = (n + 3) & ~3;
	int ipiv_stack[MAX_N_PAR + 4];
	alignas(32) double colmask_stack[MAX_N_PAR + 8];
	std::vector<int> ipiv_heap;
	std::vector<double> colmask_heap;

	int* ipiv = ipiv_stack;
	double* colmask = colmask_stack;
	if (n > MAX_N_PAR)
	{
		ipiv_heap.assign(static_cast<std::size_t>(n) + 2, 0);
		colmask_heap.assign(static_cast<std::size_t>(P), 0.0);
		ipiv = ipiv_heap.data();
		colmask = colmask_heap.data();
	}
	else
	{
		std::memset(ipiv, 0, static_cast<std::size_t>(n) * sizeof(int));
	}

	alignas(32) double max_val[4], max_idx[4];
	double best;

	const __m256d sign_mask = _mm256_set1_pd(-0.0);
	const __m256d avx_reject = _mm256_set1_pd(-1.0);
	const __m256d avx_step = _mm256_set1_pd(4.0);
	const __m256d avx_lane = _mm256_set_pd(3.0, 2.0, 1.0, 0.0);

	for (i = 1; i <= n; i++)
	{
		for (k = 0; k < n; k++)
		{
			if (ipiv[k] > 1)
			{
				error = 1;
				return;
			}
			colmask[k] = ipiv[k] ? 0.0 : -1.0;
		}
		for (k = n; k < P; k++)
			colmask[k] = 0.0;

		__m256d avx_big = _mm256_setzero_pd();
		__m256d avx_idx = _mm256_set1_pd(-1.0);

		for (j = 0; j < n; j++)
		{
			if (ipiv[j] == 1) continue;

			__m256d avx_cur = _mm256_add_pd(_mm256_set1_pd(static_cast<double>(j) * P), avx_lane);
			for (k = 0; k < P; k += 4)
			{
				__m256d avx_abs = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(&a[j][k]));
				avx_abs = _mm256_blendv_pd(avx_reject, avx_abs, _mm256_loadu_pd(&colmask[k]));

				const __m256d avx_ge = _mm256_cmp_pd(avx_abs, avx_big, _CMP_GE_OQ);
				avx_big = _mm256_blendv_pd(avx_big, avx_abs, avx_ge);
				avx_idx = _mm256_blendv_pd(avx_idx, avx_cur, avx_ge);
				avx_cur = _mm256_add_pd(avx_cur, avx_step);
			}
		}

		_mm256_store_pd(max_val, avx_big);
		_mm256_store_pd(max_idx, avx_idx);
		big = max_val[0];
		best = max_idx[0];

		for (l = 1; l < 4; l++)
		{
			if (max_val[l] > big || (max_val[l] == big && max_idx[l] > best))
			{
				big = max_val[l];
				best = max_idx[l];
			}
		}

		if (best >= 0.0)
		{
			const int idx = static_cast<int>(best);
			irow = idx / P;
			icol = idx - irow * P;
		}

		++(ipiv[icol]);
		if (irow != icol)
		{
			for (l = 0; l < n; l++) SWAP(a[irow][l], a[icol][l])
			SWAP(b[irow], b[icol])
		}

		if (a[icol][icol] == 0.0)
		{
			error = 2;
			return;
		}

		pivinv = 1.0 / a[icol][icol];
		const __m256d avx_pivinv = _mm256_set1_pd(pivinv);
		a[icol][icol] = 1.0;
		const int cyklus = (n >> 2) << 2;

		for (l = 0; l < cyklus; l += 4)
		{
			__m256d avx_a1 = _mm256_load_pd(&a[icol][l]);
			avx_a1 = _mm256_mul_pd(avx_a1, avx_pivinv);
			_mm256_store_pd(&a[icol][l], avx_a1);
		}
		if (l < n) a[icol][l] *= pivinv;
		if (l + 1 < n) a[icol][l + 1] *= pivinv;
		if (l + 2 < n) a[icol][l + 2] *= pivinv;

		b[icol] *= pivinv;

		for (ll = 0; ll < n; ll++)
		{
			if (ll != icol)
			{
				dum = a[ll][icol];
				a[ll][icol] = 0.0;
				const __m256d avx_dum = _mm256_set1_pd(dum);

				for (l = 0; l < cyklus; l += 4)
				{
					__m256d avx_a = _mm256_load_pd(&a[ll][l]);
					const __m256d avx_aa = _mm256_load_pd(&a[icol][l]);
					avx_a = _mm256_fnmadd_pd(avx_aa, avx_dum, avx_a);
					_mm256_store_pd(&a[ll][l], avx_a);
				}
				if (l < n) a[ll][l] -= a[icol][l] * dum;
				if (l + 1 < n) a[ll][l + 1] -= a[icol][l + 1] * dum;
				if (l + 2 < n) a[ll][l + 2] -= a[icol][l + 2] * dum;

				b[ll] -= b[icol] * dum;
			}
		}
	}

	error = 0;
}
#undef SWAP
