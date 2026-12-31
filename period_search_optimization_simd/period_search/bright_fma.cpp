#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>
#include "globals.h"
#include "declarations.h"
#include "constants.h"
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include "CalcStrategyFma.hpp"

static inline int ctz_u32(const unsigned m)
{
#if defined(_MSC_VER)
	unsigned long idx = 0;
	_BitScanForward(&idx, m);
	return static_cast<int>(idx);
#else
	return __builtin_ctz(m);
#endif
}

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
static inline __m256d hsum2_pd(const __m256d a, const __m256d b)
{
	const __m256d s = _mm256_hadd_pd(a, b);
	return _mm256_add_pd(s, _mm256_permute2f128_pd(s, s, 1));
}

#if defined(__GNUC__)
__attribute__((target("avx,fma"), always_inline))
#endif
static inline void compute_rot_dirs(
	const double omg, const double t,
	const double* ee, const double* ee0,
	double e_out[4], double e0_out[4],
	double de_out[4][4], double de0_out[4][4])
{
	const double f = std::fmod(omg * t + Phi_0, 2.0 * PI);
#if defined(__linux__) && defined(__GLIBC__) && defined(_GNU_SOURCE)
	double sf = 0.0, cf = 0.0;
	sincos(f, &sf, &cf);
#else
	const double cf = std::cos(f);
	const double sf = std::sin(f);
#endif

	// Blmat * ee (note Blmat[2][3] == 0)
	const double u1 = Blmat[1][1] * ee[1] + Blmat[1][2] * ee[2] + Blmat[1][3] * ee[3];
	const double u2 = Blmat[2][1] * ee[1] + Blmat[2][2] * ee[2];
	const double u3 = Blmat[3][1] * ee[1] + Blmat[3][2] * ee[2] + Blmat[3][3] * ee[3];

	e_out[1] = cf * u1 + sf * u2;
	e_out[2] = -sf * u1 + cf * u2;
	e_out[3] = u3;

	// Dblm[1] * ee (row 2 is identically zero)
	const double v11 = Dblm[1][1][1] * ee[1] + Dblm[1][1][2] * ee[2] + Dblm[1][1][3] * ee[3];
	const double v13 = Dblm[1][3][1] * ee[1] + Dblm[1][3][2] * ee[2] + Dblm[1][3][3] * ee[3];
	de_out[1][1] = cf * v11;
	de_out[2][1] = -sf * v11;
	de_out[3][1] = v13;

	// Dblm[2] * ee (col 3 is identically zero)
	const double v21 = Dblm[2][1][1] * ee[1] + Dblm[2][1][2] * ee[2];
	const double v22 = Dblm[2][2][1] * ee[1] + Dblm[2][2][2] * ee[2];
	const double v23 = Dblm[2][3][1] * ee[1] + Dblm[2][3][2] * ee[2];
	de_out[1][2] = cf * v21 + sf * v22;
	de_out[2][2] = -sf * v21 + cf * v22;
	de_out[3][2] = v23;

	// dfm * Blmat * ee (row 3 is identically zero)
	de_out[1][3] = t * e_out[2];
	de_out[2][3] = -t * e_out[1];
	de_out[3][3] = 0.0;

	// Same for ee0
	const double u01 = Blmat[1][1] * ee0[1] + Blmat[1][2] * ee0[2] + Blmat[1][3] * ee0[3];
	const double u02 = Blmat[2][1] * ee0[1] + Blmat[2][2] * ee0[2];
	const double u03 = Blmat[3][1] * ee0[1] + Blmat[3][2] * ee0[2] + Blmat[3][3] * ee0[3];

	e0_out[1] = cf * u01 + sf * u02;
	e0_out[2] = -sf * u01 + cf * u02;
	e0_out[3] = u03;

	const double v011 = Dblm[1][1][1] * ee0[1] + Dblm[1][1][2] * ee0[2] + Dblm[1][1][3] * ee0[3];
	const double v013 = Dblm[1][3][1] * ee0[1] + Dblm[1][3][2] * ee0[2] + Dblm[1][3][3] * ee0[3];
	de0_out[1][1] = cf * v011;
	de0_out[2][1] = -sf * v011;
	de0_out[3][1] = v013;

	const double v021 = Dblm[2][1][1] * ee0[1] + Dblm[2][1][2] * ee0[2];
	const double v022 = Dblm[2][2][1] * ee0[1] + Dblm[2][2][2] * ee0[2];
	const double v023 = Dblm[2][3][1] * ee0[1] + Dblm[2][3][2] * ee0[2];
	de0_out[1][2] = cf * v021 + sf * v022;
	de0_out[2][2] = -sf * v021 + cf * v022;
	de0_out[3][2] = v023;

	de0_out[1][3] = t * e0_out[2];
	de0_out[2][3] = -t * e0_out[1];
	de0_out[3][3] = 0.0;
}

template <int W>
#if defined(__GNUC__)
__attribute__((target("avx,fma"), always_inline))
#endif
static inline void dsph_accumulate_single(
	const double* const* rows, const double* dbr_in, const int incl_count,
	const int v, double* dyda, const __m256d avx_Scale)
{
	__m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0;
	__m256d a7 = a0, a8 = a0, a9 = a0, a10 = a0, a11 = a0, a12 = a0, a13 = a0;

	const int col_off = 4 * v;
#define DSPH_FMA(k) if (W > k) a##k = _mm256_fmadd_pd(pdbr, _mm256_load_pd(p + 4 * k), a##k)
	for (int j = 0; j < incl_count; j++)
	{
		const char* pf = reinterpret_cast<const char*>(rows[j + DG_PREFETCH_ROWS] + col_off);
		for (int b = 0; b < W * 32; b += 64)
			_mm_prefetch(pf + b, _MM_HINT_T0);

		const double* p = rows[j] + col_off;
		const __m256d pdbr = _mm256_broadcast_sd(&dbr_in[j]);
		DSPH_FMA(0); DSPH_FMA(1); DSPH_FMA(2); DSPH_FMA(3); DSPH_FMA(4); DSPH_FMA(5); DSPH_FMA(6);
		DSPH_FMA(7); DSPH_FMA(8); DSPH_FMA(9); DSPH_FMA(10); DSPH_FMA(11); DSPH_FMA(12); DSPH_FMA(13);
	}
#undef DSPH_FMA

#define DSPH_STORE(k) if (W > k) _mm256_store_pd(&dyda[col_off + 4 * k], _mm256_mul_pd(a##k, avx_Scale))
	DSPH_STORE(0); DSPH_STORE(1); DSPH_STORE(2); DSPH_STORE(3); DSPH_STORE(4); DSPH_STORE(5); DSPH_STORE(6);
	DSPH_STORE(7); DSPH_STORE(8); DSPH_STORE(9); DSPH_STORE(10); DSPH_STORE(11); DSPH_STORE(12); DSPH_STORE(13);
#undef DSPH_STORE
}

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
static void dsph_chunk_single(
	const int w, const double* const* rows, const double* dbr_in,
	const int incl_count, const int v, double* dyda, const __m256d avx_Scale)
{
	switch (w)
	{
		case 14: dsph_accumulate_single<14>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 13: dsph_accumulate_single<13>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 12: dsph_accumulate_single<12>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 11: dsph_accumulate_single<11>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 10: dsph_accumulate_single<10>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 9: dsph_accumulate_single<9>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 8: dsph_accumulate_single<8>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 7: dsph_accumulate_single<7>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 6: dsph_accumulate_single<6>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 5: dsph_accumulate_single<5>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 4: dsph_accumulate_single<4>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 3: dsph_accumulate_single<3>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 2: dsph_accumulate_single<2>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 1: dsph_accumulate_single<1>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		default: break;
	}
}

// 4-point batched Dsph GEMM: streams each union-visible Dsph row once for 4 points simultaneously.
// Uses W <= 3 YMM vectors x 4 points = 12 YMM accumulators (fits cleanly in 16 YMM registers).
template <int W>
#if defined(__GNUC__)
__attribute__((target("avx,fma"), always_inline))
#endif
static inline void dsph_accumulate_batch4(
	const double* const* rows, const double (*u_dbr)[4], const int u_cnt,
	const int v, double* const dyda_out[4], const __m256d avx_scale[4])
{
	__m256d a00 = _mm256_setzero_pd(), a01 = a00, a02 = a00;
	__m256d a10 = _mm256_setzero_pd(), a11 = a10, a12 = a10;
	__m256d a20 = _mm256_setzero_pd(), a21 = a20, a22 = a20;
	__m256d a30 = _mm256_setzero_pd(), a31 = a30, a32 = a30;

	const int col_off = 4 * v;
	for (int j = 0; j < u_cnt; j++)
	{
		const char* pf = reinterpret_cast<const char*>(rows[j + DG_PREFETCH_ROWS] + col_off);
		_mm_prefetch(pf, _MM_HINT_T0);
		if (W > 2) _mm_prefetch(pf + 64, _MM_HINT_T0);

		const double* p = rows[j] + col_off;
		const __m256d d0 = _mm256_load_pd(p);
		const __m256d d1 = (W > 1) ? _mm256_load_pd(p + 4) : _mm256_setzero_pd();
		const __m256d d2 = (W > 2) ? _mm256_load_pd(p + 8) : _mm256_setzero_pd();

		const __m256d w0 = _mm256_broadcast_sd(&u_dbr[j][0]);
		a00 = _mm256_fmadd_pd(w0, d0, a00);
		if (W > 1) a01 = _mm256_fmadd_pd(w0, d1, a01);
		if (W > 2) a02 = _mm256_fmadd_pd(w0, d2, a02);

		const __m256d w1 = _mm256_broadcast_sd(&u_dbr[j][1]);
		a10 = _mm256_fmadd_pd(w1, d0, a10);
		if (W > 1) a11 = _mm256_fmadd_pd(w1, d1, a11);
		if (W > 2) a12 = _mm256_fmadd_pd(w1, d2, a12);

		const __m256d w2 = _mm256_broadcast_sd(&u_dbr[j][2]);
		a20 = _mm256_fmadd_pd(w2, d0, a20);
		if (W > 1) a21 = _mm256_fmadd_pd(w2, d1, a21);
		if (W > 2) a22 = _mm256_fmadd_pd(w2, d2, a22);

		const __m256d w3 = _mm256_broadcast_sd(&u_dbr[j][3]);
		a30 = _mm256_fmadd_pd(w3, d0, a30);
		if (W > 1) a31 = _mm256_fmadd_pd(w3, d1, a31);
		if (W > 2) a32 = _mm256_fmadd_pd(w3, d2, a32);
	}

	_mm256_store_pd(&dyda_out[0][col_off], _mm256_mul_pd(a00, avx_scale[0]));
	if (W > 1) _mm256_store_pd(&dyda_out[0][col_off + 4], _mm256_mul_pd(a01, avx_scale[0]));
	if (W > 2) _mm256_store_pd(&dyda_out[0][col_off + 8], _mm256_mul_pd(a02, avx_scale[0]));

	_mm256_store_pd(&dyda_out[1][col_off], _mm256_mul_pd(a10, avx_scale[1]));
	if (W > 1) _mm256_store_pd(&dyda_out[1][col_off + 4], _mm256_mul_pd(a11, avx_scale[1]));
	if (W > 2) _mm256_store_pd(&dyda_out[1][col_off + 8], _mm256_mul_pd(a12, avx_scale[1]));

	_mm256_store_pd(&dyda_out[2][col_off], _mm256_mul_pd(a20, avx_scale[2]));
	if (W > 1) _mm256_store_pd(&dyda_out[2][col_off + 4], _mm256_mul_pd(a21, avx_scale[2]));
	if (W > 2) _mm256_store_pd(&dyda_out[2][col_off + 8], _mm256_mul_pd(a22, avx_scale[2]));

	_mm256_store_pd(&dyda_out[3][col_off], _mm256_mul_pd(a30, avx_scale[3]));
	if (W > 1) _mm256_store_pd(&dyda_out[3][col_off + 4], _mm256_mul_pd(a31, avx_scale[3]));
	if (W > 2) _mm256_store_pd(&dyda_out[3][col_off + 8], _mm256_mul_pd(a32, avx_scale[3]));
}

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
void CalcStrategyFma::bright_single(
	const double t, const double* ee, const double* ee0, const double alpha_val,
	const double omg, const double cl_val, const double cls_val, const double* php_in,
	const double inv_p2, const double p1_inv_p2_sq, const int ncoef,
	double& ymod_out, double* dyda_out, globals& gl_in)
{
	const int ncoef0 = ncoef - 2 - Nphpar;

	// Inline phasec with hoisted inv_p2 and p1_inv_p2_sq
	const double e_ph = std::exp(alpha_val * inv_p2);
	const double scale_val = 1.0 + php_in[1] * e_ph + php_in[3] * alpha_val;
	double dphp_local[N_PHOT_PAR + 1];
	dphp_local[1] = e_ph;
	dphp_local[2] = p1_inv_p2_sq * e_ph * alpha_val;
	dphp_local[3] = alpha_val;
	Scale = scale_val;

	double e_vec[4], e0_vec[4], de_mat[4][4], de0_mat[4][4];
	compute_rot_dirs(omg, t, ee, ee0, e_vec, e0_vec, de_mat, de0_mat);

	const __m256d avx_e1 = _mm256_set1_pd(e_vec[1]);
	const __m256d avx_e2 = _mm256_set1_pd(e_vec[2]);
	const __m256d avx_e3 = _mm256_set1_pd(e_vec[3]);
	const __m256d avx_e01 = _mm256_set1_pd(e0_vec[1]);
	const __m256d avx_e02 = _mm256_set1_pd(e0_vec[2]);
	const __m256d avx_e03 = _mm256_set1_pd(e0_vec[3]);

	const __m256d avx_tiny = _mm256_set1_pd(TINY);
	const __m256d avx_cl = _mm256_set1_pd(cl_val);
	const __m256d avx_cl1 = _mm256_set_pd(0.0, 0.0, 1.0, cl_val);
	const __m256d avx_cls = _mm256_set1_pd(cls_val);
	const __m256d avx_11 = _mm256_set1_pd(1.0);
	const __m256d avx_Scale = _mm256_set1_pd(scale_val);

	__m256d res_br = _mm256_setzero_pd();
	__m256d avx_dyda1 = _mm256_setzero_pd();
	__m256d avx_dyda2 = _mm256_setzero_pd();
	__m256d avx_dyda3 = _mm256_setzero_pd();
	__m256d avx_d = _mm256_setzero_pd();
	__m256d avx_d1 = _mm256_setzero_pd();

	alignas(64) double g[4];
	int incl_count = 0;
	const int stride = dsph_stride;

	for (int i = 0; i < Numfac; i += 4)
	{
		const __m256d avx_Nor1 = _mm256_load_pd(&gl_in.Nor[0][i]);
		const __m256d avx_Nor2 = _mm256_load_pd(&gl_in.Nor[1][i]);
		const __m256d avx_Nor3 = _mm256_load_pd(&gl_in.Nor[2][i]);

		__m256d avx_lmu = _mm256_mul_pd(avx_e1, avx_Nor1);
		avx_lmu = _mm256_fmadd_pd(avx_e2, avx_Nor2, avx_lmu);
		avx_lmu = _mm256_fmadd_pd(avx_e3, avx_Nor3, avx_lmu);

		__m256d avx_lmu0 = _mm256_mul_pd(avx_e01, avx_Nor1);
		avx_lmu0 = _mm256_fmadd_pd(avx_e02, avx_Nor2, avx_lmu0);
		avx_lmu0 = _mm256_fmadd_pd(avx_e03, avx_Nor3, avx_lmu0);

		const __m256d cmp = _mm256_and_pd(
			_mm256_cmp_pd(avx_lmu, avx_tiny, _CMP_GT_OS),
			_mm256_cmp_pd(avx_lmu0, avx_tiny, _CMP_GT_OS));
		const int icmp = _mm256_movemask_pd(cmp);
		if (!icmp)
			continue;

		const __m256d avx_Area = _mm256_and_pd(_mm256_load_pd(&gl_in.Area[i]), cmp);
		const __m256d avx_dnom = _mm256_blendv_pd(avx_11, _mm256_add_pd(avx_lmu, avx_lmu0), cmp);
		const __m256d avx_inv_dnom = _mm256_div_pd(avx_11, avx_dnom);
		const __m256d avx_q = _mm256_mul_pd(avx_lmu, avx_lmu0);
		const __m256d avx_s = _mm256_mul_pd(avx_q, _mm256_fmadd_pd(avx_cls, avx_inv_dnom, avx_cl));

		// Area[i] * s = Darea[i] * g_i * s, used for both brightness and Dsph weighting
		const __m256d avx_br = _mm256_mul_pd(avx_Area, avx_s);
		_mm256_store_pd(g, avx_br);
		res_br = _mm256_add_pd(res_br, avx_br);

		// dsmu and dsmu0 using single reciprocal avx_inv_dnom
		const __m256d r0 = _mm256_mul_pd(avx_lmu0, avx_inv_dnom);
		const __m256d avx_dsmu = _mm256_fmadd_pd(avx_cl, avx_lmu0, _mm256_mul_pd(avx_cls, _mm256_mul_pd(r0, r0)));
		const __m256d r1 = _mm256_mul_pd(avx_lmu, avx_inv_dnom);
		const __m256d avx_dsmu0 = _mm256_fmadd_pd(avx_cl, avx_lmu, _mm256_mul_pd(avx_cls, _mm256_mul_pd(r1, r1)));

		// Rotation derivatives (de[3][3] == de0[3][3] == 0)
		__m256d avx_sum1 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de_mat[1][1]));
		avx_sum1 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de_mat[2][1]), avx_sum1);
		avx_sum1 = _mm256_fmadd_pd(avx_Nor3, _mm256_set1_pd(de_mat[3][1]), avx_sum1);
		__m256d avx_sum10 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de0_mat[1][1]));
		avx_sum10 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de0_mat[2][1]), avx_sum10);
		avx_sum10 = _mm256_fmadd_pd(avx_Nor3, _mm256_set1_pd(de0_mat[3][1]), avx_sum10);

		__m256d avx_sum2 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de_mat[1][2]));
		avx_sum2 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de_mat[2][2]), avx_sum2);
		avx_sum2 = _mm256_fmadd_pd(avx_Nor3, _mm256_set1_pd(de_mat[3][2]), avx_sum2);
		__m256d avx_sum20 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de0_mat[1][2]));
		avx_sum20 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de0_mat[2][2]), avx_sum20);
		avx_sum20 = _mm256_fmadd_pd(avx_Nor3, _mm256_set1_pd(de0_mat[3][2]), avx_sum20);

		__m256d avx_sum3 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de_mat[1][3]));
		avx_sum3 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de_mat[2][3]), avx_sum3);
		__m256d avx_sum30 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de0_mat[1][3]));
		avx_sum30 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de0_mat[2][3]), avx_sum30);

		avx_dyda1 = _mm256_fmadd_pd(avx_Area, _mm256_fmadd_pd(avx_sum1, avx_dsmu, _mm256_mul_pd(avx_sum10, avx_dsmu0)), avx_dyda1);
		avx_dyda2 = _mm256_fmadd_pd(avx_Area, _mm256_fmadd_pd(avx_sum2, avx_dsmu, _mm256_mul_pd(avx_sum20, avx_dsmu0)), avx_dyda2);
		avx_dyda3 = _mm256_fmadd_pd(avx_Area, _mm256_fmadd_pd(avx_sum3, avx_dsmu, _mm256_mul_pd(avx_sum30, avx_dsmu0)), avx_dyda3);

		const __m256d avx_aq = _mm256_mul_pd(avx_Area, avx_q);
		avx_d = _mm256_add_pd(avx_d, avx_aq);
		avx_d1 = _mm256_fmadd_pd(avx_aq, avx_inv_dnom, avx_d1);

		for (int l = 0; l < 4; l++)
		{
			Dsph_row[incl_count] = dsph_compact.data() + static_cast<std::size_t>(i + l) * stride;
			dbr[incl_count] = g[l];
			incl_count += (icmp >> l) & 1;
		}
	}

	const double* pad_row = dsph_compact.data() + static_cast<std::size_t>(Numfac) * stride;
	for (int j = 0; j <= DG_PREFETCH_ROWS; j++)
		Dsph_row[incl_count + j] = pad_row;

	_mm256_store_pd(g, hsum2_pd(res_br, res_br));
	const double raw_ymod = g[0];

	const int nvec = (ncoef0 - 3 + 3) / 4;
	const int nchunks = (nvec + 13) / 14;
	const int wchunk = nchunks > 0 ? (nvec + nchunks - 1) / nchunks : 1;
	for (int v = 0; v < nvec; v += wchunk)
		dsph_chunk_single(nvec - v < wchunk ? nvec - v : wchunk, Dsph_row, dbr, incl_count, v, dyda_out, avx_Scale);

	_mm256_store_pd(g, _mm256_mul_pd(hsum2_pd(avx_dyda1, avx_dyda2), avx_Scale));
	dyda_out[ncoef0 - 3] = g[0];
	dyda_out[ncoef0 - 2] = g[1];
	_mm256_store_pd(g, _mm256_mul_pd(hsum2_pd(avx_dyda3, avx_dyda3), avx_Scale));
	dyda_out[ncoef0 - 1] = g[0];

	_mm256_store_pd(g, _mm256_mul_pd(_mm256_mul_pd(hsum2_pd(avx_d, avx_d1), avx_Scale), avx_cl1));
	dyda_out[ncoef - 2] = g[0];
	dyda_out[ncoef - 1] = g[1];

	for (int i = 1; i <= Nphpar; i++)
		dyda_out[ncoef0 + i - 1] = raw_ymod * dphp_local[i];

	ymod_out = raw_ymod * scale_val;
}

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
void CalcStrategyFma::bright_batch4(
	const double t[4], const double* ee[4], const double* ee0[4], const double alpha_val[4],
	const double omg, const double cl_val, const double cls_val, const double* php_in,
	const double inv_p2, const double p1_inv_p2_sq, const int ncoef,
	double ymod_out[4], double* dyda_out[4], globals& gl_in)
{
	const int ncoef0 = ncoef - 2 - Nphpar;
	const int stride = dsph_stride;

	alignas(64) double dbr_dense[4][MAX_N_FAC + 8];
	unsigned char vis_mask[(MAX_N_FAC + 7) / 4];
	const int nblocks = (Numfac + 3) >> 2;
	std::memset(vis_mask, 0, static_cast<std::size_t>(nblocks));

	const __m256d avx_tiny = _mm256_set1_pd(TINY);
	const __m256d avx_cl = _mm256_set1_pd(cl_val);
	const __m256d avx_cl1 = _mm256_set_pd(0.0, 0.0, 1.0, cl_val);
	const __m256d avx_cls = _mm256_set1_pd(cls_val);
	const __m256d avx_11 = _mm256_set1_pd(1.0);
	const __m256d avx_zero = _mm256_setzero_pd();

	__m256d avx_scales[4];
	double raw_ymods[4];
	double scale_vals[4];
	double dphp_all[4][N_PHOT_PAR + 1];
	double rot_dyda[4][3];
	double sc_dyda[4][2];

	for (int b = 0; b < 4; b++)
	{
		const double e_ph = std::exp(alpha_val[b] * inv_p2);
		const double scale_val = 1.0 + php_in[1] * e_ph + php_in[3] * alpha_val[b];
		scale_vals[b] = scale_val;
		avx_scales[b] = _mm256_set1_pd(scale_val);
		dphp_all[b][1] = e_ph;
		dphp_all[b][2] = p1_inv_p2_sq * e_ph * alpha_val[b];
		dphp_all[b][3] = alpha_val[b];

		double e_vec[4], e0_vec[4], de_mat[4][4], de0_mat[4][4];
		compute_rot_dirs(omg, t[b], ee[b], ee0[b], e_vec, e0_vec, de_mat, de0_mat);

		const __m256d avx_e1 = _mm256_set1_pd(e_vec[1]);
		const __m256d avx_e2 = _mm256_set1_pd(e_vec[2]);
		const __m256d avx_e3 = _mm256_set1_pd(e_vec[3]);
		const __m256d avx_e01 = _mm256_set1_pd(e0_vec[1]);
		const __m256d avx_e02 = _mm256_set1_pd(e0_vec[2]);
		const __m256d avx_e03 = _mm256_set1_pd(e0_vec[3]);

		__m256d res_br = _mm256_setzero_pd();
		__m256d avx_dyda1 = _mm256_setzero_pd();
		__m256d avx_dyda2 = _mm256_setzero_pd();
		__m256d avx_dyda3 = _mm256_setzero_pd();
		__m256d avx_d = _mm256_setzero_pd();
		__m256d avx_d1 = _mm256_setzero_pd();

		double* dbr_b = dbr_dense[b];

		for (int i = 0; i < Numfac; i += 4)
		{
			const __m256d avx_Nor1 = _mm256_load_pd(&gl_in.Nor[0][i]);
			const __m256d avx_Nor2 = _mm256_load_pd(&gl_in.Nor[1][i]);
			const __m256d avx_Nor3 = _mm256_load_pd(&gl_in.Nor[2][i]);

			__m256d avx_lmu = _mm256_mul_pd(avx_e1, avx_Nor1);
			avx_lmu = _mm256_fmadd_pd(avx_e2, avx_Nor2, avx_lmu);
			avx_lmu = _mm256_fmadd_pd(avx_e3, avx_Nor3, avx_lmu);

			__m256d avx_lmu0 = _mm256_mul_pd(avx_e01, avx_Nor1);
			avx_lmu0 = _mm256_fmadd_pd(avx_e02, avx_Nor2, avx_lmu0);
			avx_lmu0 = _mm256_fmadd_pd(avx_e03, avx_Nor3, avx_lmu0);

			const __m256d cmp = _mm256_and_pd(
				_mm256_cmp_pd(avx_lmu, avx_tiny, _CMP_GT_OS),
				_mm256_cmp_pd(avx_lmu0, avx_tiny, _CMP_GT_OS));
			const int icmp = _mm256_movemask_pd(cmp);
			if (!icmp)
			{
				_mm256_store_pd(&dbr_b[i], avx_zero);
				continue;
			}
			vis_mask[i >> 2] |= static_cast<unsigned char>(icmp);

			const __m256d avx_Area = _mm256_and_pd(_mm256_load_pd(&gl_in.Area[i]), cmp);
			const __m256d avx_dnom = _mm256_blendv_pd(avx_11, _mm256_add_pd(avx_lmu, avx_lmu0), cmp);
			const __m256d avx_inv_dnom = _mm256_div_pd(avx_11, avx_dnom);
			const __m256d avx_q = _mm256_mul_pd(avx_lmu, avx_lmu0);
			const __m256d avx_s = _mm256_mul_pd(avx_q, _mm256_fmadd_pd(avx_cls, avx_inv_dnom, avx_cl));

			const __m256d avx_br = _mm256_mul_pd(avx_Area, avx_s);
			_mm256_store_pd(&dbr_b[i], avx_br);
			res_br = _mm256_add_pd(res_br, avx_br);

			const __m256d r0 = _mm256_mul_pd(avx_lmu0, avx_inv_dnom);
			const __m256d avx_dsmu = _mm256_fmadd_pd(avx_cl, avx_lmu0, _mm256_mul_pd(avx_cls, _mm256_mul_pd(r0, r0)));
			const __m256d r1 = _mm256_mul_pd(avx_lmu, avx_inv_dnom);
			const __m256d avx_dsmu0 = _mm256_fmadd_pd(avx_cl, avx_lmu, _mm256_mul_pd(avx_cls, _mm256_mul_pd(r1, r1)));

			__m256d avx_sum1 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de_mat[1][1]));
			avx_sum1 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de_mat[2][1]), avx_sum1);
			avx_sum1 = _mm256_fmadd_pd(avx_Nor3, _mm256_set1_pd(de_mat[3][1]), avx_sum1);
			__m256d avx_sum10 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de0_mat[1][1]));
			avx_sum10 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de0_mat[2][1]), avx_sum10);
			avx_sum10 = _mm256_fmadd_pd(avx_Nor3, _mm256_set1_pd(de0_mat[3][1]), avx_sum10);

			__m256d avx_sum2 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de_mat[1][2]));
			avx_sum2 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de_mat[2][2]), avx_sum2);
			avx_sum2 = _mm256_fmadd_pd(avx_Nor3, _mm256_set1_pd(de_mat[3][2]), avx_sum2);
			__m256d avx_sum20 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de0_mat[1][2]));
			avx_sum20 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de0_mat[2][2]), avx_sum20);
			avx_sum20 = _mm256_fmadd_pd(avx_Nor3, _mm256_set1_pd(de0_mat[3][2]), avx_sum20);

			__m256d avx_sum3 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de_mat[1][3]));
			avx_sum3 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de_mat[2][3]), avx_sum3);
			__m256d avx_sum30 = _mm256_mul_pd(avx_Nor1, _mm256_set1_pd(de0_mat[1][3]));
			avx_sum30 = _mm256_fmadd_pd(avx_Nor2, _mm256_set1_pd(de0_mat[2][3]), avx_sum30);

			avx_dyda1 = _mm256_fmadd_pd(avx_Area, _mm256_fmadd_pd(avx_sum1, avx_dsmu, _mm256_mul_pd(avx_sum10, avx_dsmu0)), avx_dyda1);
			avx_dyda2 = _mm256_fmadd_pd(avx_Area, _mm256_fmadd_pd(avx_sum2, avx_dsmu, _mm256_mul_pd(avx_sum20, avx_dsmu0)), avx_dyda2);
			avx_dyda3 = _mm256_fmadd_pd(avx_Area, _mm256_fmadd_pd(avx_sum3, avx_dsmu, _mm256_mul_pd(avx_sum30, avx_dsmu0)), avx_dyda3);

			const __m256d avx_aq = _mm256_mul_pd(avx_Area, avx_q);
			avx_d = _mm256_add_pd(avx_d, avx_aq);
			avx_d1 = _mm256_fmadd_pd(avx_aq, avx_inv_dnom, avx_d1);
		}

		alignas(32) double tmp[4];
		_mm256_store_pd(tmp, hsum2_pd(res_br, res_br));
		raw_ymods[b] = tmp[0];

		_mm256_store_pd(tmp, _mm256_mul_pd(hsum2_pd(avx_dyda1, avx_dyda2), avx_scales[b]));
		rot_dyda[b][0] = tmp[0];
		rot_dyda[b][1] = tmp[1];
		_mm256_store_pd(tmp, _mm256_mul_pd(hsum2_pd(avx_dyda3, avx_dyda3), avx_scales[b]));
		rot_dyda[b][2] = tmp[0];

		_mm256_store_pd(tmp, _mm256_mul_pd(_mm256_mul_pd(hsum2_pd(avx_d, avx_d1), avx_scales[b]), avx_cl1));
		sc_dyda[b][0] = tmp[0];
		sc_dyda[b][1] = tmp[1];
	}
	Scale = scale_vals[3];

	// Compact union of visible facets across all 4 points
	alignas(64) double u_dbr[MAX_N_FAC + 4][4];
	int u_cnt = 0;
	for (int blk = 0; blk < nblocks; blk++)
	{
		unsigned m = vis_mask[blk];
		while (m)
		{
			const int l = ctz_u32(m);
			m &= m - 1;
			const int f = (blk << 2) + l;
			Dsph_row[u_cnt] = dsph_compact.data() + static_cast<std::size_t>(f) * stride;
			u_dbr[u_cnt][0] = dbr_dense[0][f];
			u_dbr[u_cnt][1] = dbr_dense[1][f];
			u_dbr[u_cnt][2] = dbr_dense[2][f];
			u_dbr[u_cnt][3] = dbr_dense[3][f];
			u_cnt++;
		}
	}

	const double* pad_row = dsph_compact.data() + static_cast<std::size_t>(Numfac) * stride;
	for (int j = 0; j <= DG_PREFETCH_ROWS; j++)
		Dsph_row[u_cnt + j] = pad_row;

	// Stream Dsph once per 3-vector (12-double) chunk for all 4 points simultaneously
	const int nvec = (ncoef0 - 3 + 3) / 4;
	int v = 0;
	for (; v + 3 <= nvec; v += 3)
		dsph_accumulate_batch4<3>(Dsph_row, u_dbr, u_cnt, v, dyda_out, avx_scales);
	const int rem = nvec - v;
	if (rem == 2)
		dsph_accumulate_batch4<2>(Dsph_row, u_dbr, u_cnt, v, dyda_out, avx_scales);
	else if (rem == 1)
		dsph_accumulate_batch4<1>(Dsph_row, u_dbr, u_cnt, v, dyda_out, avx_scales);

	for (int b = 0; b < 4; b++)
	{
		dyda_out[b][ncoef0 - 3] = rot_dyda[b][0];
		dyda_out[b][ncoef0 - 2] = rot_dyda[b][1];
		dyda_out[b][ncoef0 - 1] = rot_dyda[b][2];
		dyda_out[b][ncoef - 2] = sc_dyda[b][0];
		dyda_out[b][ncoef - 1] = sc_dyda[b][1];
		for (int i = 1; i <= Nphpar; i++)
			dyda_out[b][ncoef0 + i - 1] = raw_ymods[b] * dphp_all[b][i];
		ymod_out[b] = raw_ymods[b] * scale_vals[b];
	}
}

#if defined(__GNUC__)
__attribute__((target("avx,fma")))
#endif
void CalcStrategyFma::bright(const double t, std::vector<double>& cg, const int ncoef, globals& gl_in)
{
	ensure_dsph_compact();

	const int ncoef0 = ncoef - 2 - Nphpar;
	const double cl_val = std::exp(cg[ncoef - 1]);
	const double cls_val = cg[ncoef];
	double cos_alpha_val = 0.0;
	dot_product_new(gl_in.xx1, gl_in.xx2, cos_alpha_val);
	const double alpha_val = std::acos(cos_alpha_val);

	double php_local[N_PHOT_PAR + 1];
	for (int i = 1; i <= Nphpar; i++)
		php_local[i] = cg[ncoef0 + i];

	const double inv_p2 = -1.0 / php_local[2];
	const double p1_inv_p2_sq = php_local[1] / (php_local[2] * php_local[2]);

	bright_single(t, gl_in.xx1, gl_in.xx2, alpha_val, cg[ncoef0], cl_val, cls_val,
		php_local, inv_p2, p1_inv_p2_sq, ncoef, gl_in.ymod, gl_in.dyda, gl_in);
}
