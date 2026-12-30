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
#include "CalcStrategyAvx512.hpp"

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
__attribute__((target("avx512f"), always_inline))
#endif
static inline void compute_rot_dirs_avx512(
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

	const double u1 = Blmat[1][1] * ee[1] + Blmat[1][2] * ee[2] + Blmat[1][3] * ee[3];
	const double u2 = Blmat[2][1] * ee[1] + Blmat[2][2] * ee[2];
	const double u3 = Blmat[3][1] * ee[1] + Blmat[3][2] * ee[2] + Blmat[3][3] * ee[3];

	e_out[1] = cf * u1 + sf * u2;
	e_out[2] = -sf * u1 + cf * u2;
	e_out[3] = u3;

	const double v11 = Dblm[1][1][1] * ee[1] + Dblm[1][1][2] * ee[2] + Dblm[1][1][3] * ee[3];
	const double v13 = Dblm[1][3][1] * ee[1] + Dblm[1][3][2] * ee[2] + Dblm[1][3][3] * ee[3];
	de_out[1][1] = cf * v11;
	de_out[2][1] = -sf * v11;
	de_out[3][1] = v13;

	const double v21 = Dblm[2][1][1] * ee[1] + Dblm[2][1][2] * ee[2];
	const double v22 = Dblm[2][2][1] * ee[1] + Dblm[2][2][2] * ee[2];
	const double v23 = Dblm[2][3][1] * ee[1] + Dblm[2][3][2] * ee[2];
	de_out[1][2] = cf * v21 + sf * v22;
	de_out[2][2] = -sf * v21 + cf * v22;
	de_out[3][2] = v23;

	de_out[1][3] = t * e_out[2];
	de_out[2][3] = -t * e_out[1];
	de_out[3][3] = 0.0;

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
__attribute__((target("avx512f"), always_inline))
#endif
static inline void dsph_accumulate_single_avx512(
	const double* const* rows, const double* dbr_in, const int incl_count,
	const int v, double* dyda, const __m512d avx_Scale)
{
	__m512d a0 = _mm512_setzero_pd(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0;
	__m512d a7 = a0, a8 = a0, a9 = a0, a10 = a0, a11 = a0, a12 = a0, a13 = a0;

	const int col_off = 8 * v;
#define DSPH_FMA512(k) if (W > k) a##k = _mm512_fmadd_pd(pdbr, _mm512_load_pd(p + 8 * k), a##k)
	for (int j = 0; j < incl_count; j++)
	{
		const char* pf = reinterpret_cast<const char*>(rows[j + DG_PREFETCH_ROWS] + col_off);
		for (int b = 0; b < W * 64; b += 64)
			_mm_prefetch(pf + b, _MM_HINT_T0);

		const double* p = rows[j] + col_off;
		const __m512d pdbr = _mm512_set1_pd(dbr_in[j]);
		DSPH_FMA512(0); DSPH_FMA512(1); DSPH_FMA512(2); DSPH_FMA512(3); DSPH_FMA512(4); DSPH_FMA512(5); DSPH_FMA512(6);
		DSPH_FMA512(7); DSPH_FMA512(8); DSPH_FMA512(9); DSPH_FMA512(10); DSPH_FMA512(11); DSPH_FMA512(12); DSPH_FMA512(13);
	}
#undef DSPH_FMA512

#define DSPH_STORE512(k) if (W > k) _mm512_store_pd(&dyda[col_off + 8 * k], _mm512_mul_pd(a##k, avx_Scale))
	DSPH_STORE512(0); DSPH_STORE512(1); DSPH_STORE512(2); DSPH_STORE512(3); DSPH_STORE512(4); DSPH_STORE512(5); DSPH_STORE512(6);
	DSPH_STORE512(7); DSPH_STORE512(8); DSPH_STORE512(9); DSPH_STORE512(10); DSPH_STORE512(11); DSPH_STORE512(12); DSPH_STORE512(13);
#undef DSPH_STORE512
}

#if defined(__GNUC__)
__attribute__((target("avx512f")))
#endif
static void dsph_chunk_single_avx512(
	const int w, const double* const* rows, const double* dbr_in,
	const int incl_count, const int v, double* dyda, const __m512d avx_Scale)
{
	switch (w)
	{
		case 14: dsph_accumulate_single_avx512<14>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 13: dsph_accumulate_single_avx512<13>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 12: dsph_accumulate_single_avx512<12>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 11: dsph_accumulate_single_avx512<11>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 10: dsph_accumulate_single_avx512<10>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 9: dsph_accumulate_single_avx512<9>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 8: dsph_accumulate_single_avx512<8>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 7: dsph_accumulate_single_avx512<7>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 6: dsph_accumulate_single_avx512<6>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 5: dsph_accumulate_single_avx512<5>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 4: dsph_accumulate_single_avx512<4>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 3: dsph_accumulate_single_avx512<3>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 2: dsph_accumulate_single_avx512<2>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		case 1: dsph_accumulate_single_avx512<1>(rows, dbr_in, incl_count, v, dyda, avx_Scale); break;
		default: break;
	}
}

// 4-point batched AVX-512 Dsph GEMM: W <= 7 ZMMs x 4 points = 28 ZMM accumulators (fits in 32 ZMMs).
// For Lmax=6 (Ncoef=49 -> 7 ZMMs), ALL 4 points x 49 derivatives are computed in ONE single pass!
template <int W>
#if defined(__GNUC__)
__attribute__((target("avx512f"), always_inline))
#endif
static inline void dsph_accumulate_batch4_avx512(
	const double* const* rows, const double (*u_dbr)[4], const int u_cnt,
	const int v, double* const dyda_out[4], const __m512d avx_scale[4])
{
	__m512d a00 = _mm512_setzero_pd(), a01 = a00, a02 = a00, a03 = a00, a04 = a00, a05 = a00, a06 = a00;
	__m512d a10 = _mm512_setzero_pd(), a11 = a10, a12 = a10, a13 = a10, a14 = a10, a15 = a10, a16 = a10;
	__m512d a20 = _mm512_setzero_pd(), a21 = a20, a22 = a20, a23 = a20, a24 = a20, a25 = a20, a26 = a20;
	__m512d a30 = _mm512_setzero_pd(), a31 = a30, a32 = a30, a33 = a30, a34 = a30, a35 = a30, a36 = a30;

	const int col_off = 8 * v;
	for (int j = 0; j < u_cnt; j++)
	{
		const char* pf = reinterpret_cast<const char*>(rows[j + DG_PREFETCH_ROWS] + col_off);
		for (int b = 0; b < W * 64; b += 64)
			_mm_prefetch(pf + b, _MM_HINT_T0);

		const double* p = rows[j] + col_off;
		const __m512d w0 = _mm512_set1_pd(u_dbr[j][0]);
		const __m512d w1 = _mm512_set1_pd(u_dbr[j][1]);
		const __m512d w2 = _mm512_set1_pd(u_dbr[j][2]);
		const __m512d w3 = _mm512_set1_pd(u_dbr[j][3]);

#define B4_FMA(k) \
		if (W > k) { \
			const __m512d dk = _mm512_load_pd(p + 8 * k); \
			a0##k = _mm512_fmadd_pd(w0, dk, a0##k); \
			a1##k = _mm512_fmadd_pd(w1, dk, a1##k); \
			a2##k = _mm512_fmadd_pd(w2, dk, a2##k); \
			a3##k = _mm512_fmadd_pd(w3, dk, a3##k); \
		}
		B4_FMA(0); B4_FMA(1); B4_FMA(2); B4_FMA(3); B4_FMA(4); B4_FMA(5); B4_FMA(6);
#undef B4_FMA
	}

#define B4_STORE(k) \
	if (W > k) { \
		_mm512_store_pd(&dyda_out[0][col_off + 8 * k], _mm512_mul_pd(a0##k, avx_scale[0])); \
		_mm512_store_pd(&dyda_out[1][col_off + 8 * k], _mm512_mul_pd(a1##k, avx_scale[1])); \
		_mm512_store_pd(&dyda_out[2][col_off + 8 * k], _mm512_mul_pd(a2##k, avx_scale[2])); \
		_mm512_store_pd(&dyda_out[3][col_off + 8 * k], _mm512_mul_pd(a3##k, avx_scale[3])); \
	}
	B4_STORE(0); B4_STORE(1); B4_STORE(2); B4_STORE(3); B4_STORE(4); B4_STORE(5); B4_STORE(6);
#undef B4_STORE
}

#if defined(__GNUC__)
__attribute__((target("avx512f")))
#endif
static void dsph_chunk_batch4_avx512(
	const int w, const double* const* rows, const double (*u_dbr)[4],
	const int u_cnt, const int v, double* const dyda_out[4], const __m512d avx_scale[4])
{
	switch (w)
	{
		case 7: dsph_accumulate_batch4_avx512<7>(rows, u_dbr, u_cnt, v, dyda_out, avx_scale); break;
		case 6: dsph_accumulate_batch4_avx512<6>(rows, u_dbr, u_cnt, v, dyda_out, avx_scale); break;
		case 5: dsph_accumulate_batch4_avx512<5>(rows, u_dbr, u_cnt, v, dyda_out, avx_scale); break;
		case 4: dsph_accumulate_batch4_avx512<4>(rows, u_dbr, u_cnt, v, dyda_out, avx_scale); break;
		case 3: dsph_accumulate_batch4_avx512<3>(rows, u_dbr, u_cnt, v, dyda_out, avx_scale); break;
		case 2: dsph_accumulate_batch4_avx512<2>(rows, u_dbr, u_cnt, v, dyda_out, avx_scale); break;
		case 1: dsph_accumulate_batch4_avx512<1>(rows, u_dbr, u_cnt, v, dyda_out, avx_scale); break;
		default: break;
	}
}

#if defined(__GNUC__)
__attribute__((target("avx512f")))
#endif
void CalcStrategyAvx512::bright_single(
	const double t, const double* ee, const double* ee0, const double alpha_val,
	const double omg, const double cl_val, const double cls_val, const double* php_in,
	const double inv_p2, const double p1_inv_p2_sq, const int ncoef,
	double& ymod_out, double* dyda_out, globals& gl_in)
{
	const int ncoef0 = ncoef - 2 - Nphpar;

	const double e_ph = std::exp(alpha_val * inv_p2);
	const double scale_val = 1.0 + php_in[1] * e_ph + php_in[3] * alpha_val;
	double dphp_local[N_PHOT_PAR + 1];
	dphp_local[1] = e_ph;
	dphp_local[2] = p1_inv_p2_sq * e_ph * alpha_val;
	dphp_local[3] = alpha_val;
	Scale = scale_val;

	double e_vec[4], e0_vec[4], de_mat[4][4], de0_mat[4][4];
	compute_rot_dirs_avx512(omg, t, ee, ee0, e_vec, e0_vec, de_mat, de0_mat);

	const __m512d avx_e1 = _mm512_set1_pd(e_vec[1]);
	const __m512d avx_e2 = _mm512_set1_pd(e_vec[2]);
	const __m512d avx_e3 = _mm512_set1_pd(e_vec[3]);
	const __m512d avx_e01 = _mm512_set1_pd(e0_vec[1]);
	const __m512d avx_e02 = _mm512_set1_pd(e0_vec[2]);
	const __m512d avx_e03 = _mm512_set1_pd(e0_vec[3]);

	const __m512d avx_de11 = _mm512_set1_pd(de_mat[1][1]);
	const __m512d avx_de12 = _mm512_set1_pd(de_mat[1][2]);
	const __m512d avx_de13 = _mm512_set1_pd(de_mat[1][3]);
	const __m512d avx_de21 = _mm512_set1_pd(de_mat[2][1]);
	const __m512d avx_de22 = _mm512_set1_pd(de_mat[2][2]);
	const __m512d avx_de23 = _mm512_set1_pd(de_mat[2][3]);
	const __m512d avx_de31 = _mm512_set1_pd(de_mat[3][1]);
	const __m512d avx_de32 = _mm512_set1_pd(de_mat[3][2]);
	const __m512d avx_de011 = _mm512_set1_pd(de0_mat[1][1]);
	const __m512d avx_de012 = _mm512_set1_pd(de0_mat[1][2]);
	const __m512d avx_de013 = _mm512_set1_pd(de0_mat[1][3]);
	const __m512d avx_de021 = _mm512_set1_pd(de0_mat[2][1]);
	const __m512d avx_de022 = _mm512_set1_pd(de0_mat[2][2]);
	const __m512d avx_de023 = _mm512_set1_pd(de0_mat[2][3]);
	const __m512d avx_de031 = _mm512_set1_pd(de0_mat[3][1]);
	const __m512d avx_de032 = _mm512_set1_pd(de0_mat[3][2]);

	const __m512d avx_tiny = _mm512_set1_pd(TINY);
	const __m512d avx_cl = _mm512_set1_pd(cl_val);
	const __m512d avx_cls = _mm512_set1_pd(cls_val);
	const __m512d avx_11 = _mm512_set1_pd(1.0);
	const __m512d avx_Scale = _mm512_set1_pd(scale_val);

	__m512d res_br = _mm512_setzero_pd();
	__m512d avx_dyda1 = _mm512_setzero_pd();
	__m512d avx_dyda2 = _mm512_setzero_pd();
	__m512d avx_dyda3 = _mm512_setzero_pd();
	__m512d avx_d = _mm512_setzero_pd();
	__m512d avx_d1 = _mm512_setzero_pd();

	alignas(64) double g[8];
	int incl_count = 0;
	const int stride = dsph_stride;

	for (int i = 0; i < Numfac; i += 8)
	{
		const __m512d avx_Nor1 = _mm512_load_pd(&gl_in.Nor[0][i]);
		const __m512d avx_Nor2 = _mm512_load_pd(&gl_in.Nor[1][i]);
		const __m512d avx_Nor3 = _mm512_load_pd(&gl_in.Nor[2][i]);

		__m512d avx_lmu = _mm512_mul_pd(avx_e1, avx_Nor1);
		avx_lmu = _mm512_fmadd_pd(avx_e2, avx_Nor2, avx_lmu);
		avx_lmu = _mm512_fmadd_pd(avx_e3, avx_Nor3, avx_lmu);

		__m512d avx_lmu0 = _mm512_mul_pd(avx_e01, avx_Nor1);
		avx_lmu0 = _mm512_fmadd_pd(avx_e02, avx_Nor2, avx_lmu0);
		avx_lmu0 = _mm512_fmadd_pd(avx_e03, avx_Nor3, avx_lmu0);

		const __mmask8 cmp = _mm512_cmp_pd_mask(avx_lmu, avx_tiny, _CMP_GT_OS)
			& _mm512_cmp_pd_mask(avx_lmu0, avx_tiny, _CMP_GT_OS);
		const int icmp = cmp;
		if (!icmp)
			continue;

		const __m512d avx_Area = _mm512_maskz_load_pd(cmp, &gl_in.Area[i]);
		const __m512d avx_dnom = _mm512_mask_add_pd(avx_11, cmp, avx_lmu, avx_lmu0);
		const __m512d avx_inv_dnom = _mm512_div_pd(avx_11, avx_dnom);
		const __m512d avx_q = _mm512_mul_pd(avx_lmu, avx_lmu0);
		const __m512d avx_s = _mm512_mul_pd(avx_q, _mm512_fmadd_pd(avx_cls, avx_inv_dnom, avx_cl));

		const __m512d avx_br = _mm512_mul_pd(avx_Area, avx_s);
		_mm512_store_pd(g, avx_br);
		res_br = _mm512_add_pd(res_br, avx_br);

		const __m512d r0 = _mm512_mul_pd(avx_lmu0, avx_inv_dnom);
		const __m512d avx_dsmu = _mm512_fmadd_pd(avx_cl, avx_lmu0, _mm512_mul_pd(avx_cls, _mm512_mul_pd(r0, r0)));
		const __m512d r1 = _mm512_mul_pd(avx_lmu, avx_inv_dnom);
		const __m512d avx_dsmu0 = _mm512_fmadd_pd(avx_cl, avx_lmu, _mm512_mul_pd(avx_cls, _mm512_mul_pd(r1, r1)));

		__m512d avx_sum1 = _mm512_mul_pd(avx_Nor1, avx_de11);
		avx_sum1 = _mm512_fmadd_pd(avx_Nor2, avx_de21, avx_sum1);
		avx_sum1 = _mm512_fmadd_pd(avx_Nor3, avx_de31, avx_sum1);
		__m512d avx_sum10 = _mm512_mul_pd(avx_Nor1, avx_de011);
		avx_sum10 = _mm512_fmadd_pd(avx_Nor2, avx_de021, avx_sum10);
		avx_sum10 = _mm512_fmadd_pd(avx_Nor3, avx_de031, avx_sum10);

		__m512d avx_sum2 = _mm512_mul_pd(avx_Nor1, avx_de12);
		avx_sum2 = _mm512_fmadd_pd(avx_Nor2, avx_de22, avx_sum2);
		avx_sum2 = _mm512_fmadd_pd(avx_Nor3, avx_de32, avx_sum2);
		__m512d avx_sum20 = _mm512_mul_pd(avx_Nor1, avx_de012);
		avx_sum20 = _mm512_fmadd_pd(avx_Nor2, avx_de022, avx_sum20);
		avx_sum20 = _mm512_fmadd_pd(avx_Nor3, avx_de032, avx_sum20);

		__m512d avx_sum3 = _mm512_mul_pd(avx_Nor1, avx_de13);
		avx_sum3 = _mm512_fmadd_pd(avx_Nor2, avx_de23, avx_sum3);
		__m512d avx_sum30 = _mm512_mul_pd(avx_Nor1, avx_de013);
		avx_sum30 = _mm512_fmadd_pd(avx_Nor2, avx_de023, avx_sum30);

		avx_dyda1 = _mm512_fmadd_pd(avx_Area, _mm512_fmadd_pd(avx_sum1, avx_dsmu, _mm512_mul_pd(avx_sum10, avx_dsmu0)), avx_dyda1);
		avx_dyda2 = _mm512_fmadd_pd(avx_Area, _mm512_fmadd_pd(avx_sum2, avx_dsmu, _mm512_mul_pd(avx_sum20, avx_dsmu0)), avx_dyda2);
		avx_dyda3 = _mm512_fmadd_pd(avx_Area, _mm512_fmadd_pd(avx_sum3, avx_dsmu, _mm512_mul_pd(avx_sum30, avx_dsmu0)), avx_dyda3);

		const __m512d avx_aq = _mm512_mul_pd(avx_Area, avx_q);
		avx_d = _mm512_add_pd(avx_d, avx_aq);
		avx_d1 = _mm512_fmadd_pd(avx_aq, avx_inv_dnom, avx_d1);

		for (int l = 0; l < 8; l++)
		{
			Dsph_row[incl_count] = dsph_compact.data() + static_cast<std::size_t>(i + l) * stride;
			dbr[incl_count] = g[l];
			incl_count += (icmp >> l) & 1;
		}
	}

	const double* pad_row = dsph_compact.data() + static_cast<std::size_t>(Numfac) * stride;
	for (int j = 0; j <= DG_PREFETCH_ROWS; j++)
		Dsph_row[incl_count + j] = pad_row;

	const double raw_ymod = _mm512_reduce_add_pd(res_br);

	const int nvec = (ncoef0 - 3 + 7) / 8;
	const int nchunks = (nvec + 13) / 14;
	const int wchunk = nchunks > 0 ? (nvec + nchunks - 1) / nchunks : 1;
	for (int v = 0; v < nvec; v += wchunk)
		dsph_chunk_single_avx512(nvec - v < wchunk ? nvec - v : wchunk, Dsph_row, dbr, incl_count, v, dyda_out, avx_Scale);

	dyda_out[ncoef0 - 3] = _mm512_reduce_add_pd(avx_dyda1) * scale_val;
	dyda_out[ncoef0 - 2] = _mm512_reduce_add_pd(avx_dyda2) * scale_val;
	dyda_out[ncoef0 - 1] = _mm512_reduce_add_pd(avx_dyda3) * scale_val;

	dyda_out[ncoef - 2] = _mm512_reduce_add_pd(avx_d) * scale_val * cl_val;
	dyda_out[ncoef - 1] = _mm512_reduce_add_pd(avx_d1) * scale_val;

	for (int i = 1; i <= Nphpar; i++)
		dyda_out[ncoef0 + i - 1] = raw_ymod * dphp_local[i];

	ymod_out = raw_ymod * scale_val;
}

#if defined(__GNUC__)
__attribute__((target("avx512f")))
#endif
void CalcStrategyAvx512::bright_batch4(
	const double t[4], const double* ee[4], const double* ee0[4], const double alpha_val[4],
	const double omg, const double cl_val, const double cls_val, const double* php_in,
	const double inv_p2, const double p1_inv_p2_sq, const int ncoef,
	double ymod_out[4], double* dyda_out[4], globals& gl_in)
{
	const int ncoef0 = ncoef - 2 - Nphpar;
	const int stride = dsph_stride;

	alignas(64) double dbr_dense[4][MAX_N_FAC + 8];
	unsigned char vis_mask[(MAX_N_FAC + 7) / 8];
	const int nblocks = (Numfac + 7) >> 3;
	std::memset(vis_mask, 0, static_cast<std::size_t>(nblocks));

	const __m512d avx_tiny = _mm512_set1_pd(TINY);
	const __m512d avx_cl = _mm512_set1_pd(cl_val);
	const __m512d avx_cls = _mm512_set1_pd(cls_val);
	const __m512d avx_11 = _mm512_set1_pd(1.0);
	const __m512d avx_zero = _mm512_setzero_pd();

	__m512d avx_scales[4];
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
		avx_scales[b] = _mm512_set1_pd(scale_val);
		dphp_all[b][1] = e_ph;
		dphp_all[b][2] = p1_inv_p2_sq * e_ph * alpha_val[b];
		dphp_all[b][3] = alpha_val[b];

		double e_vec[4], e0_vec[4], de_mat[4][4], de0_mat[4][4];
		compute_rot_dirs_avx512(omg, t[b], ee[b], ee0[b], e_vec, e0_vec, de_mat, de0_mat);

		const __m512d avx_e1 = _mm512_set1_pd(e_vec[1]);
		const __m512d avx_e2 = _mm512_set1_pd(e_vec[2]);
		const __m512d avx_e3 = _mm512_set1_pd(e_vec[3]);
		const __m512d avx_e01 = _mm512_set1_pd(e0_vec[1]);
		const __m512d avx_e02 = _mm512_set1_pd(e0_vec[2]);
		const __m512d avx_e03 = _mm512_set1_pd(e0_vec[3]);

		const __m512d avx_de11 = _mm512_set1_pd(de_mat[1][1]);
		const __m512d avx_de12 = _mm512_set1_pd(de_mat[1][2]);
		const __m512d avx_de13 = _mm512_set1_pd(de_mat[1][3]);
		const __m512d avx_de21 = _mm512_set1_pd(de_mat[2][1]);
		const __m512d avx_de22 = _mm512_set1_pd(de_mat[2][2]);
		const __m512d avx_de23 = _mm512_set1_pd(de_mat[2][3]);
		const __m512d avx_de31 = _mm512_set1_pd(de_mat[3][1]);
		const __m512d avx_de32 = _mm512_set1_pd(de_mat[3][2]);
		const __m512d avx_de011 = _mm512_set1_pd(de0_mat[1][1]);
		const __m512d avx_de012 = _mm512_set1_pd(de0_mat[1][2]);
		const __m512d avx_de013 = _mm512_set1_pd(de0_mat[1][3]);
		const __m512d avx_de021 = _mm512_set1_pd(de0_mat[2][1]);
		const __m512d avx_de022 = _mm512_set1_pd(de0_mat[2][2]);
		const __m512d avx_de023 = _mm512_set1_pd(de0_mat[2][3]);
		const __m512d avx_de031 = _mm512_set1_pd(de0_mat[3][1]);
		const __m512d avx_de032 = _mm512_set1_pd(de0_mat[3][2]);

		__m512d res_br = _mm512_setzero_pd();
		__m512d avx_dyda1 = _mm512_setzero_pd();
		__m512d avx_dyda2 = _mm512_setzero_pd();
		__m512d avx_dyda3 = _mm512_setzero_pd();
		__m512d avx_d = _mm512_setzero_pd();
		__m512d avx_d1 = _mm512_setzero_pd();

		double* dbr_b = dbr_dense[b];

		for (int i = 0; i < Numfac; i += 8)
		{
			const __m512d avx_Nor1 = _mm512_load_pd(&gl_in.Nor[0][i]);
			const __m512d avx_Nor2 = _mm512_load_pd(&gl_in.Nor[1][i]);
			const __m512d avx_Nor3 = _mm512_load_pd(&gl_in.Nor[2][i]);

			__m512d avx_lmu = _mm512_mul_pd(avx_e1, avx_Nor1);
			avx_lmu = _mm512_fmadd_pd(avx_e2, avx_Nor2, avx_lmu);
			avx_lmu = _mm512_fmadd_pd(avx_e3, avx_Nor3, avx_lmu);

			__m512d avx_lmu0 = _mm512_mul_pd(avx_e01, avx_Nor1);
			avx_lmu0 = _mm512_fmadd_pd(avx_e02, avx_Nor2, avx_lmu0);
			avx_lmu0 = _mm512_fmadd_pd(avx_e03, avx_Nor3, avx_lmu0);

			const __mmask8 cmp = _mm512_cmp_pd_mask(avx_lmu, avx_tiny, _CMP_GT_OS)
				& _mm512_cmp_pd_mask(avx_lmu0, avx_tiny, _CMP_GT_OS);
			const int icmp = cmp;
			if (!icmp)
			{
				_mm512_store_pd(&dbr_b[i], avx_zero);
				continue;
			}
			vis_mask[i >> 3] |= static_cast<unsigned char>(icmp);

			const __m512d avx_Area = _mm512_maskz_load_pd(cmp, &gl_in.Area[i]);
			const __m512d avx_dnom = _mm512_mask_add_pd(avx_11, cmp, avx_lmu, avx_lmu0);
			const __m512d avx_inv_dnom = _mm512_div_pd(avx_11, avx_dnom);
			const __m512d avx_q = _mm512_mul_pd(avx_lmu, avx_lmu0);
			const __m512d avx_s = _mm512_mul_pd(avx_q, _mm512_fmadd_pd(avx_cls, avx_inv_dnom, avx_cl));

			const __m512d avx_br = _mm512_mul_pd(avx_Area, avx_s);
			_mm512_store_pd(&dbr_b[i], avx_br);
			res_br = _mm512_add_pd(res_br, avx_br);

			const __m512d r0 = _mm512_mul_pd(avx_lmu0, avx_inv_dnom);
			const __m512d avx_dsmu = _mm512_fmadd_pd(avx_cl, avx_lmu0, _mm512_mul_pd(avx_cls, _mm512_mul_pd(r0, r0)));
			const __m512d r1 = _mm512_mul_pd(avx_lmu, avx_inv_dnom);
			const __m512d avx_dsmu0 = _mm512_fmadd_pd(avx_cl, avx_lmu, _mm512_mul_pd(avx_cls, _mm512_mul_pd(r1, r1)));

			__m512d avx_sum1 = _mm512_mul_pd(avx_Nor1, avx_de11);
			avx_sum1 = _mm512_fmadd_pd(avx_Nor2, avx_de21, avx_sum1);
			avx_sum1 = _mm512_fmadd_pd(avx_Nor3, avx_de31, avx_sum1);
			__m512d avx_sum10 = _mm512_mul_pd(avx_Nor1, avx_de011);
			avx_sum10 = _mm512_fmadd_pd(avx_Nor2, avx_de021, avx_sum10);
			avx_sum10 = _mm512_fmadd_pd(avx_Nor3, avx_de031, avx_sum10);

			__m512d avx_sum2 = _mm512_mul_pd(avx_Nor1, avx_de12);
			avx_sum2 = _mm512_fmadd_pd(avx_Nor2, avx_de22, avx_sum2);
			avx_sum2 = _mm512_fmadd_pd(avx_Nor3, avx_de32, avx_sum2);
			__m512d avx_sum20 = _mm512_mul_pd(avx_Nor1, avx_de012);
			avx_sum20 = _mm512_fmadd_pd(avx_Nor2, avx_de022, avx_sum20);
			avx_sum20 = _mm512_fmadd_pd(avx_Nor3, avx_de032, avx_sum20);

			__m512d avx_sum3 = _mm512_mul_pd(avx_Nor1, avx_de13);
			avx_sum3 = _mm512_fmadd_pd(avx_Nor2, avx_de23, avx_sum3);
			__m512d avx_sum30 = _mm512_mul_pd(avx_Nor1, avx_de013);
			avx_sum30 = _mm512_fmadd_pd(avx_Nor2, avx_de023, avx_sum30);

			avx_dyda1 = _mm512_fmadd_pd(avx_Area, _mm512_fmadd_pd(avx_sum1, avx_dsmu, _mm512_mul_pd(avx_sum10, avx_dsmu0)), avx_dyda1);
			avx_dyda2 = _mm512_fmadd_pd(avx_Area, _mm512_fmadd_pd(avx_sum2, avx_dsmu, _mm512_mul_pd(avx_sum20, avx_dsmu0)), avx_dyda2);
			avx_dyda3 = _mm512_fmadd_pd(avx_Area, _mm512_fmadd_pd(avx_sum3, avx_dsmu, _mm512_mul_pd(avx_sum30, avx_dsmu0)), avx_dyda3);

			const __m512d avx_aq = _mm512_mul_pd(avx_Area, avx_q);
			avx_d = _mm512_add_pd(avx_d, avx_aq);
			avx_d1 = _mm512_fmadd_pd(avx_aq, avx_inv_dnom, avx_d1);
		}

		raw_ymods[b] = _mm512_reduce_add_pd(res_br);
		rot_dyda[b][0] = _mm512_reduce_add_pd(avx_dyda1) * scale_val;
		rot_dyda[b][1] = _mm512_reduce_add_pd(avx_dyda2) * scale_val;
		rot_dyda[b][2] = _mm512_reduce_add_pd(avx_dyda3) * scale_val;
		sc_dyda[b][0] = _mm512_reduce_add_pd(avx_d) * scale_val * cl_val;
		sc_dyda[b][1] = _mm512_reduce_add_pd(avx_d1) * scale_val;
	}
	Scale = scale_vals[3];

	alignas(64) double u_dbr[MAX_N_FAC + 4][4];
	int u_cnt = 0;
	for (int blk = 0; blk < nblocks; blk++)
	{
		unsigned m = vis_mask[blk];
		while (m)
		{
			const int l = ctz_u32(m);
			m &= m - 1;
			const int f = (blk << 3) + l;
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

	const int nvec = (ncoef0 - 3 + 7) / 8;
	for (int v = 0; v < nvec; v += 7)
	{
		const int w = (nvec - v < 7) ? (nvec - v) : 7;
		dsph_chunk_batch4_avx512(w, Dsph_row, u_dbr, u_cnt, v, dyda_out, avx_scales);
	}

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
__attribute__((target("avx512f")))
#endif
void CalcStrategyAvx512::bright(const double t, std::vector<double>& cg, const int ncoef, globals& gl_in)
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
