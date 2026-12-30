#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>
#include "globals.h"
#include "declarations.h"
#include <immintrin.h>
#include "CalcStrategyFma.hpp"
#include "arrayHelpers.hpp"

void CalcStrategyFma::ensure_alpha_cache(
	const std::vector<std::vector<double>>& x1,
	const std::vector<std::vector<double>>& x2,
	const int total_pts)
{
	if (total_pts <= 0)
		return;
	const double sig1 = x1[1][1];
	const double sig2 = x2[1][1];
	if (alpha_cache.size() > static_cast<std::size_t>(total_pts) &&
		alpha_x1_ptr == x1.data() &&
		alpha_x2_ptr == x2.data() &&
		alpha_x1_size == x1.size() &&
		alpha_sig1 == sig1 &&
		alpha_sig2 == sig2)
	{
		return;
	}

	alpha_cache.resize(static_cast<std::size_t>(total_pts) + 1);
	for (int np = 1; np <= total_pts; np++)
	{
		double dot = x1[np][1] * x2[np][1] + x1[np][2] * x2[np][2] + x1[np][3] * x2[np][3];
		if (dot > 1.0) dot = 1.0;
		else if (dot < -1.0) dot = -1.0;
		alpha_cache[np] = std::acos(dot);
	}
	alpha_x1_ptr = x1.data();
	alpha_x2_ptr = x2.data();
	alpha_x1_size = x1.size();
	alpha_sig1 = sig1;
	alpha_sig2 = sig2;
}

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
static inline void syrk_update_fma(
	double* const* a_rows, const double (*W_tile)[MAX_N_PAR + 8],
	const double (*D_tile)[MAX_N_PAR + 8], const int mfit, const int kb)
{
	int j = 0;
	for (; j + 4 <= mfit; j += 4)
	{
		double* a0 = a_rows[j];
		double* a1 = a_rows[j + 1];
		double* a2 = a_rows[j + 2];
		double* a3 = a_rows[j + 3];

		const int k_lim = j + 4;
		int k = 0;
		for (; k + 8 <= k_lim; k += 8)
		{
			__m256d c00 = _mm256_load_pd(a0 + k);
			__m256d c01 = _mm256_load_pd(a0 + k + 4);
			__m256d c10 = _mm256_load_pd(a1 + k);
			__m256d c11 = _mm256_load_pd(a1 + k + 4);
			__m256d c20 = _mm256_load_pd(a2 + k);
			__m256d c21 = _mm256_load_pd(a2 + k + 4);
			__m256d c30 = _mm256_load_pd(a3 + k);
			__m256d c31 = _mm256_load_pd(a3 + k + 4);

			for (int p = 0; p < kb; p++)
			{
				const __m256d d0 = _mm256_load_pd(&D_tile[p][k]);
				const __m256d d1 = _mm256_load_pd(&D_tile[p][k + 4]);
				const __m256d w0 = _mm256_broadcast_sd(&W_tile[p][j]);
				const __m256d w1 = _mm256_broadcast_sd(&W_tile[p][j + 1]);
				const __m256d w2 = _mm256_broadcast_sd(&W_tile[p][j + 2]);
				const __m256d w3 = _mm256_broadcast_sd(&W_tile[p][j + 3]);

				c00 = _mm256_fmadd_pd(w0, d0, c00);
				c01 = _mm256_fmadd_pd(w0, d1, c01);
				c10 = _mm256_fmadd_pd(w1, d0, c10);
				c11 = _mm256_fmadd_pd(w1, d1, c11);
				c20 = _mm256_fmadd_pd(w2, d0, c20);
				c21 = _mm256_fmadd_pd(w2, d1, c21);
				c30 = _mm256_fmadd_pd(w3, d0, c30);
				c31 = _mm256_fmadd_pd(w3, d1, c31);
			}

			_mm256_store_pd(a0 + k, c00);
			_mm256_store_pd(a0 + k + 4, c01);
			_mm256_store_pd(a1 + k, c10);
			_mm256_store_pd(a1 + k + 4, c11);
			_mm256_store_pd(a2 + k, c20);
			_mm256_store_pd(a2 + k + 4, c21);
			_mm256_store_pd(a3 + k, c30);
			_mm256_store_pd(a3 + k + 4, c31);
		}
		for (; k < k_lim; k += 4)
		{
			__m256d c0 = _mm256_load_pd(a0 + k);
			__m256d c1 = _mm256_load_pd(a1 + k);
			__m256d c2 = _mm256_load_pd(a2 + k);
			__m256d c3 = _mm256_load_pd(a3 + k);

			for (int p = 0; p < kb; p++)
			{
				const __m256d d0 = _mm256_load_pd(&D_tile[p][k]);
				c0 = _mm256_fmadd_pd(_mm256_broadcast_sd(&W_tile[p][j]), d0, c0);
				c1 = _mm256_fmadd_pd(_mm256_broadcast_sd(&W_tile[p][j + 1]), d0, c1);
				c2 = _mm256_fmadd_pd(_mm256_broadcast_sd(&W_tile[p][j + 2]), d0, c2);
				c3 = _mm256_fmadd_pd(_mm256_broadcast_sd(&W_tile[p][j + 3]), d0, c3);
			}

			_mm256_store_pd(a0 + k, c0);
			_mm256_store_pd(a1 + k, c1);
			_mm256_store_pd(a2 + k, c2);
			_mm256_store_pd(a3 + k, c3);
		}
	}
	for (; j < mfit; j++)
	{
		double* aj = a_rows[j];
		const int k_lim = (j + 4) & ~3;
		for (int k = 0; k < k_lim; k += 4)
		{
			__m256d c0 = _mm256_load_pd(aj + k);
			for (int p = 0; p < kb; p++)
				c0 = _mm256_fmadd_pd(_mm256_broadcast_sd(&W_tile[p][j]), _mm256_load_pd(&D_tile[p][k]), c0);
			_mm256_store_pd(aj + k, c0);
		}
	}
}

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
/**
 * @brief Computes the normal matrix (alpha) and RHS vector (beta) for Levenberg-Marquardt.
 *
 * Uses 4-point batched brightness evaluation, hoisted workunit-constant phase angles and
 * scattering parameters, compact 64-byte-aligned dytemp storage, fused relative-LC
 * renormalization, and L1D-resident register-blocked rank-16 SYRK accumulation.
 */
void CalcStrategyFma::mrqcof(
	std::vector<std::vector<double>>& x1, std::vector<std::vector<double>>& x2,
	std::vector<double>& x3, std::vector<double>& y,
	std::vector<double>& sig, std::vector<double>& a, std::vector<int>& ia, int ma,
	std::vector<double>& beta_out, int mfit, int /*lastone*/, int /*lastma*/,
	double& trial_chisq, globals& gl_in, const bool isCovar)
{
#if defined __GNUC__
	AlignedOuterVector& alpha_mat = isCovar ? gl_in.covar : gl_in.alpha;
#else
	auto& alpha_mat = isCovar ? gl_in.covar : gl_in.alpha;
#endif

	CalcStrategyFma::curv(a, gl_in);
	blmatrix(a[ma - 4 - Nphpar], a[ma - 3 - Nphpar]);

	const int mfit_pad = (mfit + 7) & ~7;
	const int ma_pad = (ma + 7) & ~7;

	// Use stack-allocated L1D-resident accumulator when mfit <= 64
	constexpr int LOC_MAX = 64;
	alignas(64) double alpha_loc[LOC_MAX][LOC_MAX];
	double* a_rows[MAX_N_PAR + 8];
	const bool use_loc = (mfit <= LOC_MAX);

	if (use_loc)
	{
		for (int j = 0; j < mfit; j++)
		{
			std::memset(alpha_loc[j], 0, static_cast<std::size_t>(mfit_pad) * sizeof(double));
			a_rows[j] = alpha_loc[j];
			beta_out[j] = 0.0;
		}
	}
	else
	{
		for (int j = 0; j < mfit; j++)
		{
			std::memset(alpha_mat[j].data(), 0, static_cast<std::size_t>(mfit_pad) * sizeof(double));
			a_rows[j] = alpha_mat[j].data();
			beta_out[j] = 0.0;
		}
	}

	// Build compact fitted-parameter index map once per mrqcof call
	int fit_idx[MAX_N_PAR + 8];
	int nf = 0;
	for (int l = 0; l < ma; l++)
	{
		if (ia[l])
			fit_idx[nf++] = l;
	}
	const bool contiguous_fit = (nf == mfit && mfit > 0 && (fit_idx[mfit - 1] - fit_idx[0] == mfit - 1));
	const int fit_off = contiguous_fit ? fit_idx[0] : 0;

	// Hoist per-mrqcof constants outside all lightcurve/point loops
	const int ncoef_base = ma - 2 - Nphpar;
	const double cl_val = std::exp(a[ma - 1]);
	const double cls_val = a[ma];
	double php_local[N_PHOT_PAR + 1];
	for (int p = 1; p <= Nphpar; p++)
		php_local[p] = a[ncoef_base + p];
	const double inv_p2 = -1.0 / php_local[2];
	const double p1_inv_p2_sq = php_local[1] / (php_local[2] * php_local[2]);
	const double omg = a[ncoef_base];

	int total_bright_pts = 0;
	int max_lpts = 0;
	for (int i = 1; i <= gl_in.Lcurves; i++)
	{
		if (i < gl_in.Lcurves)
			total_bright_pts += gl_in.Lpoints[i];
		if (gl_in.Lpoints[i] > max_lpts)
			max_lpts = gl_in.Lpoints[i];
	}
	ensure_alpha_cache(x1, x2, total_bright_pts);

	const std::size_t need_flat = static_cast<std::size_t>(max_lpts + 1) * static_cast<std::size_t>(ma_pad);
	if (dytemp_flat.size() < need_flat)
		dytemp_flat.resize(need_flat, 0.0);

	trial_chisq = 0.0;
	int np = 0;
	int np2 = 0;

	constexpr int K_BLK = 16;
	alignas(64) double D_tile[K_BLK][MAX_N_PAR + 8];
	alignas(64) double W_tile[K_BLK][MAX_N_PAR + 8];
	alignas(64) double dave_aligned[MAX_N_PAR + 16];

	for (int i = 1; i <= gl_in.Lcurves; i++)
	{
		const int lpts = gl_in.Lpoints[i];
		const bool is_rel = (gl_in.Inrel[i] != 0);

		if (is_rel)
		{
			gl_in.ave = 0.0;
			std::memset(dave_aligned, 0, static_cast<std::size_t>(ma_pad) * sizeof(double));
		}

		if (i < gl_in.Lcurves)
		{
			int jp = 1;
			for (; jp + 3 <= lpts; jp += 4)
			{
				const double t4[4] = { x3[np + 1], x3[np + 2], x3[np + 3], x3[np + 4] };
				const double* ee4[4] = { x1[np + 1].data(), x1[np + 2].data(), x1[np + 3].data(), x1[np + 4].data() };
				const double* ee04[4] = { x2[np + 1].data(), x2[np + 2].data(), x2[np + 3].data(), x2[np + 4].data() };
				const double a4[4] = { alpha_cache[np + 1], alpha_cache[np + 2], alpha_cache[np + 3], alpha_cache[np + 4] };
				double ym4[4];
				double* out_ptrs[4] = {
					dytemp_flat.data() + static_cast<std::size_t>(jp) * ma_pad,
					dytemp_flat.data() + static_cast<std::size_t>(jp + 1) * ma_pad,
					dytemp_flat.data() + static_cast<std::size_t>(jp + 2) * ma_pad,
					dytemp_flat.data() + static_cast<std::size_t>(jp + 3) * ma_pad
				};

				bright_batch4(t4, ee4, ee04, a4, omg, cl_val, cls_val,
					php_local, inv_p2, p1_inv_p2_sq, ma, ym4, out_ptrs, gl_in);
				np += 4;

				gl_in.ytemp[jp] = ym4[0];
				gl_in.ytemp[jp + 1] = ym4[1];
				gl_in.ytemp[jp + 2] = ym4[2];
				gl_in.ytemp[jp + 3] = ym4[3];

				if (is_rel)
				{
					gl_in.ave += (ym4[0] + ym4[1]) + (ym4[2] + ym4[3]);
					const double* r0 = out_ptrs[0];
					const double* r1 = out_ptrs[1];
					const double* r2 = out_ptrs[2];
					const double* r3 = out_ptrs[3];
					for (int l = 0; l < ma_pad; l += 4)
					{
						const __m256d s01 = _mm256_add_pd(_mm256_load_pd(r0 + l), _mm256_load_pd(r1 + l));
						const __m256d s23 = _mm256_add_pd(_mm256_load_pd(r2 + l), _mm256_load_pd(r3 + l));
						const __m256d va = _mm256_load_pd(dave_aligned + l);
						_mm256_store_pd(dave_aligned + l, _mm256_add_pd(va, _mm256_add_pd(s01, s23)));
					}
				}
			}

			for (; jp <= lpts; jp++)
			{
				np++;
				double* dst_row = dytemp_flat.data() + static_cast<std::size_t>(jp) * ma_pad;
				bright_single(x3[np], x1[np].data(), x2[np].data(), alpha_cache[np],
					omg, cl_val, cls_val, php_local, inv_p2, p1_inv_p2_sq, ma,
					gl_in.ymod, dst_row, gl_in);
				gl_in.ytemp[jp] = gl_in.ymod;
				if (is_rel)
				{
					gl_in.ave += gl_in.ymod;
					for (int l = 0; l < ma_pad; l += 4)
					{
						const __m256d vd = _mm256_load_pd(dst_row + l);
						const __m256d va = _mm256_load_pd(dave_aligned + l);
						_mm256_store_pd(dave_aligned + l, _mm256_add_pd(va, vd));
					}
				}
			}
		}
		else
		{
			for (int jp = 1; jp <= lpts; jp++)
			{
				np++;
				CalcStrategyFma::conv(jp, ma, gl_in);
				gl_in.ytemp[jp] = gl_in.ymod;
				double* dst_row = dytemp_flat.data() + static_cast<std::size_t>(jp) * ma_pad;
				for (int l = 0; l < ma_pad; l += 4)
					_mm256_store_pd(dst_row + l, _mm256_load_pd(&gl_in.dyda[l]));
				if (is_rel)
				{
					gl_in.ave += gl_in.ymod;
					for (int l = 0; l < ma_pad; l += 4)
					{
						const __m256d vd = _mm256_load_pd(dst_row + l);
						const __m256d va = _mm256_load_pd(dave_aligned + l);
						_mm256_store_pd(dave_aligned + l, _mm256_add_pd(va, vd));
					}
				}
			}
		}

		if (Lastcall != 1)
		{
			const double inv_ave = is_rel ? (1.0 / gl_in.ave) : 0.0;
			const double lpts_inv_ave = is_rel ? (static_cast<double>(lpts) * inv_ave) : 0.0;

			alignas(64) double dave_fit[MAX_N_PAR + 8];
			if (is_rel)
			{
				for (int c = 0; c < mfit; c++)
					dave_fit[c] = dave_aligned[fit_idx[c]] * inv_ave;
				for (int c = mfit; c < mfit_pad; c++)
					dave_fit[c] = 0.0;
			}

			for (int jp0 = 1; jp0 <= lpts; jp0 += K_BLK)
			{
				const int kb = (std::min)(K_BLK, lpts - jp0 + 1);

				for (int p = 0; p < kb; p++)
				{
					const int jp = jp0 + p;
					np2++;

					const double* src = dytemp_flat.data() + static_cast<std::size_t>(jp) * ma_pad;
					double* drow = D_tile[p];
					double* wrow = W_tile[p];

					double ymod_p = gl_in.ytemp[jp];
					const double s_val = sig[np2];
					const double sig2iwght = gl_in.Weight[np2] / (s_val * s_val);

					if (is_rel)
					{
						const double coef = s_val * lpts_inv_ave;
						if (contiguous_fit)
						{
							const __m256d v_ymod = _mm256_set1_pd(ymod_p);
							const __m256d v_coef = _mm256_set1_pd(coef);
							const double* src_f = src + fit_off;
							int c = 0;
							for (; c + 4 <= mfit; c += 4)
							{
								const __m256d vs = _mm256_loadu_pd(src_f + c);
								const __m256d vd = _mm256_load_pd(dave_fit + c);
								_mm256_store_pd(drow + c, _mm256_mul_pd(_mm256_fnmadd_pd(v_ymod, vd, vs), v_coef));
							}
							for (; c < mfit; c++)
								drow[c] = (src_f[c] - ymod_p * dave_fit[c]) * coef;
						}
						else
						{
							for (int c = 0; c < mfit; c++)
								drow[c] = (src[fit_idx[c]] - ymod_p * dave_fit[c]) * coef;
						}
						if (ia[0])
							drow[0] = 0.0;
						ymod_p *= coef;
					}
					else if (contiguous_fit)
					{
						const double* src_f = src + fit_off;
						int c = 0;
						for (; c + 4 <= mfit; c += 4)
							_mm256_store_pd(drow + c, _mm256_loadu_pd(src_f + c));
						for (; c < mfit; c++)
							drow[c] = src_f[c];
					}
					else
					{
						for (int c = 0; c < mfit; c++)
							drow[c] = src[fit_idx[c]];
					}
					for (int c = mfit; c < mfit_pad; c++)
						drow[c] = 0.0;

					const double dy = y[np2] - ymod_p;
					trial_chisq += dy * dy * sig2iwght;

					const __m256d v_sw = _mm256_set1_pd(sig2iwght);
					const __m256d v_bw = _mm256_set1_pd(dy * sig2iwght);
					int c = 0;
					for (; c + 4 <= mfit; c += 4)
					{
						const __m256d vd = _mm256_load_pd(drow + c);
						_mm256_store_pd(wrow + c, _mm256_mul_pd(vd, v_sw));
						const __m256d vb = _mm256_loadu_pd(&beta_out[c]);
						_mm256_storeu_pd(&beta_out[c], _mm256_fmadd_pd(v_bw, vd, vb));
					}
					for (; c < mfit; c++)
					{
						wrow[c] = drow[c] * sig2iwght;
						beta_out[c] += (dy * sig2iwght) * drow[c];
					}
					for (; c < mfit_pad; c++)
						wrow[c] = 0.0;
				}

				syrk_update_fma(a_rows, W_tile, D_tile, mfit, kb);
			}
		}
	}

	if (use_loc)
	{
		for (int j = 0; j < mfit; j++)
		{
			for (int k = 0; k <= j; k++)
			{
				const double val = alpha_loc[j][k];
				alpha_mat[j][k] = val;
				alpha_mat[k][j] = val;
			}
		}
	}
	else
	{
		for (int j = 1; j < mfit; j++)
			for (int k = 0; k < j; k++)
				alpha_mat[k][j] = alpha_mat[j][k];
	}
}
