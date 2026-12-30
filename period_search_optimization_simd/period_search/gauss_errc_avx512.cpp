/* Cholesky SPD fast path with Numerical Recipes Gauss-Jordan fallback */

#define SWAP(a,b) {temp=(a);(a)=(b);(b)=temp;}

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <immintrin.h>
#include "declarations.h"
#include "CalcStrategyAvx512.hpp"

#if defined(__GNUC__)
__attribute__((target("avx512f,avx512dq")))
#endif
/**
 * @brief Solves the LM normal equations A * x = b in-place (overwriting b).
 *
 * Fast path: stack-allocated AVX-512 Cholesky (L L^T) factorization (1/3 n^3 FLOPs,
 * zero heap allocations). Falls back automatically to stack-allocated AVX-512
 * Gauss-Jordan elimination if A is not numerically SPD or exceeds CHOL_MAX.
 */
void CalcStrategyAvx512::gauss_errc(struct globals& gl_in, const int n, std::vector<double>& b, int& error)
{
	auto& a = gl_in.covar;

	constexpr int CHOL_MAX = 128;
	if (n > 0 && n <= CHOL_MAX)
	{
		alignas(64) double L[CHOL_MAX][CHOL_MAX];
		alignas(64) double y[CHOL_MAX];
		bool spd = true;

		for (int j = 0; j < n; j++)
		{
			const double* Lj = L[j];
			__m512d vsum = _mm512_setzero_pd();
			int k = 0;
			for (; k + 8 <= j; k += 8)
			{
				const __m512d vk = _mm512_load_pd(Lj + k);
				vsum = _mm512_fmadd_pd(vk, vk, vsum);
			}
			double sum = _mm512_reduce_add_pd(vsum);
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

			int i = j + 1;
			for (; i + 4 <= n; i += 4)
			{
				const double* Li0 = L[i];
				const double* Li1 = L[i + 1];
				const double* Li2 = L[i + 2];
				const double* Li3 = L[i + 3];
				__m512d s0 = _mm512_setzero_pd();
				__m512d s1 = _mm512_setzero_pd();
				__m512d s2 = _mm512_setzero_pd();
				__m512d s3 = _mm512_setzero_pd();

				int kk = 0;
				for (; kk + 8 <= j; kk += 8)
				{
					const __m512d vj = _mm512_load_pd(Lj + kk);
					s0 = _mm512_fmadd_pd(_mm512_load_pd(Li0 + kk), vj, s0);
					s1 = _mm512_fmadd_pd(_mm512_load_pd(Li1 + kk), vj, s1);
					s2 = _mm512_fmadd_pd(_mm512_load_pd(Li2 + kk), vj, s2);
					s3 = _mm512_fmadd_pd(_mm512_load_pd(Li3 + kk), vj, s3);
				}
				double d0 = _mm512_reduce_add_pd(s0);
				double d1 = _mm512_reduce_add_pd(s1);
				double d2 = _mm512_reduce_add_pd(s2);
				double d3 = _mm512_reduce_add_pd(s3);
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
				__m512d s0 = _mm512_setzero_pd();
				int kk = 0;
				for (; kk + 8 <= j; kk += 8)
					s0 = _mm512_fmadd_pd(_mm512_load_pd(Li + kk), _mm512_load_pd(Lj + kk), s0);
				double d0 = _mm512_reduce_add_pd(s0);
				for (; kk < j; kk++)
					d0 += Li[kk] * Lj[kk];
				L[i][j] = (a[i][j] - d0) * inv_diag;
			}
		}

		if (spd)
		{
			for (int i = 0; i < n; i++)
			{
				const double* Li = L[i];
				__m512d vsum = _mm512_setzero_pd();
				int k = 0;
				for (; k + 8 <= i; k += 8)
					vsum = _mm512_fmadd_pd(_mm512_load_pd(Li + k), _mm512_load_pd(y + k), vsum);
				double sum = _mm512_reduce_add_pd(vsum);
				for (; k < i; k++)
					sum += Li[k] * y[k];
				y[i] = (b[i] - sum) / Li[i];
			}

			for (int i = n - 1; i >= 0; i--)
			{
				const double xi = y[i] / L[i][i];
				y[i] = xi;
				const __m512d vxi = _mm512_set1_pd(xi);
				const double* Li = L[i];
				int k = 0;
				for (; k + 8 <= i; k += 8)
				{
					const __m512d vy = _mm512_load_pd(y + k);
					_mm512_store_pd(y + k, _mm512_fnmadd_pd(vxi, _mm512_load_pd(Li + k), vy));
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

	// Fallback: stack-allocated AVX-512 Gauss-Jordan elimination
	int i, icol = 0, irow = 0, j, k, l, ll;
	double big, dum, pivinv, temp;

	const int P = (n + 7) & ~7;
	int ipiv_stack[MAX_N_PAR + 4];
	unsigned char colmask_stack[(MAX_N_PAR + 15) >> 3];
	std::vector<int> ipiv_heap;
	std::vector<unsigned char> colmask_heap;

	int* ipiv = ipiv_stack;
	unsigned char* colmask = colmask_stack;
	if (n > MAX_N_PAR)
	{
		ipiv_heap.assign(static_cast<std::size_t>(n) + 2, 0);
		colmask_heap.assign(static_cast<std::size_t>(P >> 3), 0);
		ipiv = ipiv_heap.data();
		colmask = colmask_heap.data();
	}
	else
	{
		std::memset(ipiv, 0, static_cast<std::size_t>(n) * sizeof(int));
	}

	alignas(64) double max_val[8], max_idx[8];
	double best;

	const __m512d sign_mask = _mm512_set1_pd(-0.0);
	const __m512d avx_step = _mm512_set1_pd(8.0);
	const __m512d avx_lane = _mm512_set_pd(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);

	for (i = 1; i <= n; i++)
	{
		for (k = 0; k < P; k += 8)
		{
			__mmask8 m = 0;
			for (l = 0; l < 8 && k + l < n; l++)
			{
				if (ipiv[k + l] > 1)
				{
					error = 1;
					return;
				}
				if (ipiv[k + l] == 0)
					m |= static_cast<__mmask8>(1u << l);
			}
			colmask[k >> 3] = m;
		}

		__m512d avx_big = _mm512_setzero_pd();
		__m512d avx_idx = _mm512_set1_pd(-1.0);

		for (j = 0; j < n; j++)
		{
			if (ipiv[j] == 1) continue;

			__m512d avx_cur = _mm512_add_pd(_mm512_set1_pd(static_cast<double>(j) * P), avx_lane);
			for (k = 0; k < P; k += 8)
			{
				const __mmask8 cmk = colmask[k >> 3];
				const __m512d avx_abs = _mm512_andnot_pd(sign_mask, _mm512_maskz_loadu_pd(cmk, &a[j][k]));
				const __mmask8 avx_ge = _mm512_mask_cmp_pd_mask(cmk, avx_abs, avx_big, _CMP_GE_OQ);
				avx_big = _mm512_mask_mov_pd(avx_big, avx_ge, avx_abs);
				avx_idx = _mm512_mask_mov_pd(avx_idx, avx_ge, avx_cur);
				avx_cur = _mm512_add_pd(avx_cur, avx_step);
			}
		}

		_mm512_store_pd(max_val, avx_big);
		_mm512_store_pd(max_idx, avx_idx);
		big = max_val[0];
		best = max_idx[0];

		for (l = 1; l < 8; l++)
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
		const __m512d avx_pivinv = _mm512_set1_pd(pivinv);
		a[icol][icol] = 1.0;

		for (l = 0; l + 7 < n; l += 8)
		{
			__m512d avx_a1 = _mm512_load_pd(&a[icol][l]);
			avx_a1 = _mm512_mul_pd(avx_a1, avx_pivinv);
			_mm512_store_pd(&a[icol][l], avx_a1);
		}
		if (l < n)
		{
			const int rem = n - l;
			const __mmask8 mask = static_cast<__mmask8>((1u << rem) - 1u);
			__m512d avx_a1 = _mm512_maskz_loadu_pd(mask, &a[icol][l]);
			avx_a1 = _mm512_mask_mul_pd(avx_a1, mask, avx_a1, avx_pivinv);
			_mm512_mask_storeu_pd(&a[icol][l], mask, avx_a1);
		}

		b[icol] *= pivinv;
		for (ll = 0; ll < n; ll++)
		{
			if (ll != icol)
			{
				dum = a[ll][icol];
				a[ll][icol] = 0.0;
				const __m512d avx_dum = _mm512_set1_pd(dum);
				for (l = 0; l + 7 < n; l += 8)
				{
					__m512d avx_a = _mm512_load_pd(&a[ll][l]);
					const __m512d avx_aa = _mm512_load_pd(&a[icol][l]);
					avx_a = _mm512_fnmadd_pd(avx_aa, avx_dum, avx_a);
					_mm512_store_pd(&a[ll][l], avx_a);
				}
				if (l < n)
				{
					const int rem = n - l;
					const __mmask8 mask = static_cast<__mmask8>((1u << rem) - 1u);
					__m512d avx_a = _mm512_maskz_loadu_pd(mask, &a[ll][l]);
					const __m512d avx_aa = _mm512_maskz_loadu_pd(mask, &a[icol][l]);
					avx_a = _mm512_mask_fnmadd_pd(avx_aa, mask, avx_dum, avx_a);
					_mm512_mask_store_pd(&a[ll][l], mask, avx_a);
				}
				b[ll] -= b[icol] * dum;
			}
		}
	}

	error = 0;
}
#undef SWAP
