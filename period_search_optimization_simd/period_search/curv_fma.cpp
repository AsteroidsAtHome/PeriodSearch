#include <cmath>
#include <cstring>
#include <vector>
#include <immintrin.h>
#include "globals.h"
#include "CalcStrategyFma.hpp"

void CalcStrategyFma::ensure_dsph_compact()
{
	const int stride = (Ncoef + 7) & ~7;
	if (dsph_ready &&
		dsph_numfac == Numfac &&
		dsph_ncoef == Ncoef &&
		dsph_stride == stride &&
		dsph_sig0 == Dsph[1][1] &&
		dsph_sig1 == Dsph[Numfac][Ncoef])
	{
		return;
	}

	dsph_stride = stride;
	dsph_numfac = Numfac;
	dsph_ncoef = Ncoef;
	dsph_sig0 = Dsph[1][1];
	dsph_sig1 = Dsph[Numfac][Ncoef];

	const std::size_t need = static_cast<std::size_t>(Numfac + 1) * static_cast<std::size_t>(stride);
	if (dsph_compact.size() < need)
		dsph_compact.resize(need, 0.0);

	double* base = dsph_compact.data();
	for (int i = 0; i < Numfac; i++)
	{
		double* row = base + static_cast<std::size_t>(i) * stride;
		for (int k = 0; k < Ncoef; k++)
			row[k] = Dsph[i + 1][k + 1];
		for (int k = Ncoef; k < stride; k++)
			row[k] = 0.0;
	}

	// Zero-fill a trailing padding row for prefetch/tail safety.
	double* pad_row = base + static_cast<std::size_t>(Numfac) * stride;
	std::memset(pad_row, 0, static_cast<std::size_t>(stride) * sizeof(double));
	dsph_ready = true;
}

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
/**
 * @brief Computes the curvature function and facet area from the Laplace series.
 *
 * Evaluates g_i = dot(cg[1..Ncoef], Dsph[i][1..Ncoef]) directly against the
 * read-only 64-byte-aligned compact Dsph table and updates gl_in.Area[i] = gl_in.Darea[i] * exp(g_i)
 * without materializing the 113+ KB gl_in.Dg matrix.
 */
void CalcStrategyFma::curv(std::vector<double>& cg, globals& gl_in)
{
	ensure_dsph_compact();

	const int stride = dsph_stride;
	alignas(64) double cg_pad[MAX_N_PAR + 8];
	for (int k = 0; k < Ncoef; k++)
		cg_pad[k] = cg[k + 1];
	for (int k = Ncoef; k < stride; k++)
		cg_pad[k] = 0.0;

	const double* dsph_base = dsph_compact.data();
	for (int i = 0; i < Numfac; i++)
	{
		const double* row = dsph_base + static_cast<std::size_t>(i) * stride;
		__m256d acc0 = _mm256_setzero_pd();
		__m256d acc1 = _mm256_setzero_pd();

		int k = 0;
		for (; k + 8 <= stride; k += 8)
		{
			acc0 = _mm256_fmadd_pd(_mm256_load_pd(row + k), _mm256_load_pd(cg_pad + k), acc0);
			acc1 = _mm256_fmadd_pd(_mm256_load_pd(row + k + 4), _mm256_load_pd(cg_pad + k + 4), acc1);
		}
		for (; k < stride; k += 4)
		{
			acc0 = _mm256_fmadd_pd(_mm256_load_pd(row + k), _mm256_load_pd(cg_pad + k), acc0);
		}

		acc0 = _mm256_add_pd(acc0, acc1);
		const __m128d lo = _mm256_castpd256_pd128(acc0);
		const __m128d hi = _mm256_extractf128_pd(acc0, 1);
		const __m128d s2 = _mm_add_pd(lo, hi);
		const __m128d s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
		const double g = _mm_cvtsd_f64(s1);

		gl_in.Area[i] = gl_in.Darea[i] * std::exp(g);
	}
}
