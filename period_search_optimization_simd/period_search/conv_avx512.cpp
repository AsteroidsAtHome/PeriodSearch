#include <cstddef>
#include <cstring>
#include "globals.h"
#include <immintrin.h>
#include "CalcStrategyAvx512.hpp"
#include "arrayHelpers.hpp"

#if defined(__GNUC__)
__attribute__((target("avx512f")))
#endif
/**
 * @brief Computes the convexity regularization function using compact Dsph directly.
 *
 * Uses Area[i] * Dsph[i][j] = Darea[i] * Dg[i][j] to avoid materializing gl_in.Dg.
 */
void CalcStrategyAvx512::conv(const int nc, const int ma, globals& gl_in)
{
	ensure_dsph_compact();

	gl_in.ymod = 0.0;
	const int ma_pad = (ma + 7) & ~7;
	std::memset(gl_in.dyda, 0, static_cast<std::size_t>(ma_pad) * sizeof(double));

	const int stride = dsph_stride;
	const double* dsph_base = dsph_compact.data();
	const double* nor_row = gl_in.Nor[nc - 1];

	for (int i = 0; i < Numfac; i++)
	{
		const double w = gl_in.Area[i] * nor_row[i];
		gl_in.ymod += w;

		const __m512d avx_w = _mm512_set1_pd(w);
		const double* dsph_row = dsph_base + static_cast<std::size_t>(i) * stride;

		for (int j = 0; j < Ncoef; j += 8)
		{
			__m512d avx_dres = _mm512_load_pd(&gl_in.dyda[j]);
			const __m512d avx_dsph = _mm512_load_pd(dsph_row + j);
			avx_dres = _mm512_fmadd_pd(avx_w, avx_dsph, avx_dres);
			_mm512_store_pd(&gl_in.dyda[j], avx_dres);
		}
	}
}
