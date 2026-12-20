#define SWAP(a,b) {temp=(a);(a)=(b);(b)=temp;}

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <string.h>
#include "declarations.h"
#include "CalcStrategyAsimd.hpp"

#if defined __GNUG__ && !defined __clang__
__attribute__((__target__("arch=armv8-a+simd")))
#elif defined __GNUG__ && __clang__
// NOTE: The following generates warning: unsupported architecture 'armv8-a+simd' in the 'target' attribute string; 'target' attribute ignored [-Wignored-attributes]
// __attribute__((target("arch=armv8-a+simd")))
#endif

/**
* @brief Solves a linear system of equations using Gaussian elimination with partial pivoting.
*
* This function implements the Gaussian elimination algorithm with partial pivoting to solve a
* linear system of equations. It rearranges the covariance matrix and the right-hand side vector
* to find the solution.
*
* @param gl A reference to a globals structure containing the covariance matrix and other global data.
* @param n The dimension of the system (number of equations/variables).
* @param b A vector of doubles representing the right-hand side vector of the system.
* @param error An integer reference to store error codes:
*              - 0: No error
*              - 1: Singular matrix
*              - 2: Zero pivot element
*
* @note The function modifies the covariance matrix `covar` in place.
*
* @source Numerical Recipes
*
* @date 8.11.2006
*/
void CalcStrategyAsimd::gauss_errc(struct globals& gl, const int n, std::vector<double>& b, int &error)
{
	int i, icol = 0, irow = 0, j, k, l, ll;
	double big, dum, pivinv, temp;

	auto& a = gl.covar;

	std::vector<int> indxc(n + 1), indxr(n + 1);
	std::vector<std::uint64_t> used(n, 0);

	for (i = 1; i <= n; i++)
	{
		// Select the last row containing the largest magnitude. Mask used
		// columns with -1 so that even a zero pivot remains eligible.
		big = 0.0;
		for (j = 0; j < n; ++j)
		{
			if (used[j])
				continue;

			const double* row = a[j].data();
			const float64x2_t skip = vdupq_n_f64(-1.0);
			float64x2_t best = skip;
			for (k = 0; k + 1 < n; k += 2)
			{
				const float64x2_t mag = vabsq_f64(vld1q_f64(row + k));
				best = vmaxnmq_f64(best, vbslq_f64(vld1q_u64(used.data() + k), skip, mag));
			}
			double value = vmaxnmvq_f64(best);
			if (k < n && !used[k] && fabs(row[k]) > value)
				value = fabs(row[k]);
			if (value >= big)
			{
				big = value;
				irow = j;
			}
		}

		// Scan backwards to preserve the original >= tie break.
		for (k = n - 1; k >= 0; --k)
			if (!used[k] && fabs(a[irow][k]) == big)
				break;
		if (k < 0)
		{
			error = 1;
			return;
		}
		icol = k;
		used[icol] = UINT64_MAX;
		if (irow != icol)
		{
			for (l = 0; l < n; l++) SWAP(a[irow][l], a[icol][l])
				SWAP(b[irow], b[icol])
		}

		indxr[i] = irow;
		indxc[i] = icol;

		if (a[icol][icol] == 0.0)
		{
			error = 2;
			return;
		}

		pivinv = 1.0 / a[icol][icol];
		float64x2_t avx_pivinv = vdupq_n_f64(pivinv);
		a[icol][icol] = 1.0;

        for (l = 0; l < (n - 1); l += 2) {
            float64x2_t avx_a1 = vld1q_f64(&a[icol][l]);
            avx_a1 = vmulq_f64(avx_a1, avx_pivinv);
            vst1q_f64(&a[icol][l], avx_a1);
        }

		if (l==(n-1)) a[icol][l] *= pivinv; //last odd value

		b[icol] *= pivinv;
		for (ll = 0; ll < n; ll++)
		{
			if (ll != icol)
			{
				dum = a[ll][icol];
				a[ll][icol] = 0.0;
				float64x2_t avx_dum = vdupq_n_f64(dum);

                for (l = 0; l < (n - 1); l += 2) {
                    float64x2_t avx_a = vld1q_f64(&a[ll][l]);
                    float64x2_t avx_aa = vld1q_f64(&a[icol][l]);
                    float64x2_t avx_result = vmlsq_f64(avx_a, avx_aa, avx_dum);
                    vst1q_f64(&a[ll][l], avx_result);
                }

				if (l == (n - 1)) a[ll][l] -= a[icol][l] * dum; //last odd value

				b[ll] -= b[icol] * dum;
			}
		}
	}

	for (l = n; l >= 1; l--)
	{
		if (indxr[l] != indxc[l])
			for (k = 0; k < n; k++)
			{
				SWAP(a[k][indxr[l]], a[k][indxc[l]]);
			}
	}

	error = 0;

	return;
}
#undef SWAP
