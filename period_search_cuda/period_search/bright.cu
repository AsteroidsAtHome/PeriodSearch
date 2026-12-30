/* computes integrated brightness of all visible and illuminated areas
   and its derivatives

   8.11.2006

   2026: rewritten as a warp-cooperative kernel for memory locality.

   Key ideas (measured on a Tesla V100, see the pull request for numbers):

   * The per-block matrix Dg is rank-1 redundant: curv() computes
	 Dg[i + k*Numfac1] = g_i * CUDA_Dsph[i][k], and bright consumed it as
	 dbr_i * Dg[..] with dbr_i = Darea_i * s. Since Area_i = Darea_i * g_i,
	 the g factor folds into the weight:

	 dbr_i * Dg[i][k] == (Area_i * s) * CUDA_Dsph[i][k]

	 so every block gathers from the ONE global, facet-major, read-only
	 CUDA_Dsph matrix (cache-resident for all blocks) instead of a private
	 ~116 KB Dg that thrashes L1/L2 with 8-byte scattered reads.

   * One block of CUDA_BLOCK_DIM threads processes one (frequency, pole)
	 context, one data point per thread (ported from the OpenCL build, which
	 ran ~2x faster on the same GPU than the former one-warp-per-context,
	 two-points-at-a-time version): see bright_curve1() below.

   * dytemp is stored transposed - dytempT[(jp-1)*DYT_STRIDE + l] - so the
	 derivative writes here and the tile reads in MrqcofCurve2 are coalesced.
	 This requires ma <= DYT_STRIDE-1 = 63 (any spherical-harmonics degree
	 up to 6, i.e. every production workunit); the host enforces it.

   * The per-point geometry (the former matrix_neo pass) is computed
	 in-kernel, by the thread that owns the point: the de, de0, e_1..e0_3 and
	 jp_Scale/jp_dphp per-point global buffers are gone entirely.
*/

#include <cmath>
#include "globals_CUDA.h"
#include "declarations_CUDA.h"
#include <device_launch_parameters.h>

/* per-point geometry, replaces matrix_neo: everything bright needs about a
   single data point, written to po[GEOM_PT_SIZE] (shared memory).
   layout: 0..15 the 16 nonzero de/de0 sums' factors
		   (gde{e,e0}{col1,col2,col3} in the naming below),
		   16..21 e_1..e_3, e0_1..e0_3, 22 Scale, 23 dphp_1, 24 dphp_2,
		   25 dphp_3 (= alpha)
   The rotation math is the same as matrix_neo's Blmat/Dblm matrix products,
   just with the zero entries folded away; inv[] carries the four nonzero
   primitives taken from Blmat after blmatrix(). */


__device__ void __forceinline__ bright_point_geometry(int lnp,
	double const* __restrict__ inv,
	float* __restrict__ po)
{
	const float ee_1 = CUDA_eeF[lnp * 3 + 0];
	const float ee0_1 = CUDA_ee0F[lnp * 3 + 0];
	const float ee_2 = CUDA_eeF[lnp * 3 + 1];
	const float ee0_2 = CUDA_ee0F[lnp * 3 + 1];
	const float ee_3 = CUDA_eeF[lnp * 3 + 2];
	const float ee0_3 = CUDA_ee0F[lnp * 3 + 2];
	const double t = CUDA_tim[lnp];
	const float tf = (float)t;

	/* Precomputed solar phase angle alpha (computed once in FP64 on host) */
	const float alpha = CUDA_alphaF[lnp];

	/* Exp-lin model (const.term=1.) */
	const float inv1 = (float)inv[1];
	const float inv2 = (float)inv[2];
	const float inv3 = (float)inv[3];
	const float ef = expf(-alpha / inv2);
	po[22] = 1.0f + inv1 * ef + inv3 * alpha;         /* Scale */
	po[23] = ef;                                       /* dphp_1 */
	po[24] = inv1 * ef * alpha / (inv2 * inv2);        /* dphp_2 */
	po[25] = alpha;                                    /* dphp_3 */

	/* Keep phase reduction (omega * t + Phi_0) mod 2*PI strictly in FP64
	   without invoking slow fmod() */
	double f = inv[0] * t + CUDA_Phi_0;
	f -= (2.0 * PI) * floor(f * (1.0 / (2.0 * PI)));
	float sf, cf;
	sincosf((float)f, &sf, &cf);

	/* the four nonzero Blmat primitives (set by blmatrix):
	   inv[7] = Blmat[1][3] = -sin(beta)   inv[8]  = Blmat[3][3] = cos(beta)
	   inv[9] = Blmat[2][1] = -sin(lambda) inv[10] = Blmat[2][2] = cos(lambda) */
	const float Blmat02 = (float)inv[7], Blmat22 = (float)inv[8];
	const float Blmat10 = (float)inv[9], Blmat11 = (float)inv[10];
	const float Blmat00 = Blmat11 * Blmat22;
	const float Blmat01 = Blmat22 * -Blmat10;
	const float msf = -sf;
	const float cbl00 = cf * Blmat00;
	const float sbl10 = sf * Blmat10;
	const float cbl10 = cf * Blmat10;
	const float sbl11 = sf * Blmat11;
	const float cbl11 = cf * Blmat11;
	const float cbl01 = cf * Blmat01;
	const float sbl00 = msf * Blmat00;
	const float sbl01 = msf * Blmat01;

	const float gde020 = Blmat00 * ee_1 + Blmat01 * ee_2 + Blmat02 * ee_3;
	const float gde120 = Blmat00 * ee0_1 + Blmat01 * ee0_2 + Blmat02 * ee0_3;

	const float tmat41 = -cbl01 - sbl11;
	const float tmat51 = -sbl01 - cbl11;
	const float tmat42 = cbl00 + sbl10;
	const float tmat52 = sbl00 + cbl10;

	const float gde001 = tmat41 * ee_1 + tmat42 * ee_2;
	const float gde101 = tmat41 * ee0_1 + tmat42 * ee0_2;
	const float gde011 = tmat51 * ee_1 + tmat52 * ee_2;
	const float gde111 = tmat51 * ee0_1 + tmat52 * ee0_2;

	const float tmat01 = cbl00 + sbl10;
	const float tmat11 = sbl00 + cbl10;
	const float tmat02 = cbl01 + sbl11;
	const float tmat12 = sbl01 + cbl11;
	const float tmat03 = cf * Blmat02;
	const float tmat13 = msf * Blmat02;

	const float ge00 = tmat01 * ee_1 + tmat02 * ee_2 + tmat03 * ee_3;
	const float ge10 = tmat01 * ee0_1 + tmat02 * ee0_2 + tmat03 * ee0_3;
	const float ge01 = tmat11 * ee_1 + tmat12 * ee_2 + tmat13 * ee_3;
	const float ge11 = tmat11 * ee0_1 + tmat12 * ee0_2 + tmat13 * ee0_3;

	const float Blmat20 = Blmat11 * -Blmat02;
	const float Blmat21 = Blmat02 * Blmat10;
	const float gde002 = tf * ge01;
	const float gde102 = tf * ge11;
	const float gde012 = -tf * ge00;
	const float gde112 = -tf * ge10;

	const float ge02 = Blmat20 * ee_1 + Blmat21 * ee_2 + Blmat22 * ee_3;
	const float ge12 = Blmat20 * ee0_1 + Blmat21 * ee0_2 + Blmat22 * ee0_3;
	const float gde021 = -Blmat21 * ee_1 + Blmat20 * ee_2;
	const float gde121 = -Blmat21 * ee0_1 + Blmat20 * ee0_2;

	const float tmat31 = sf * Blmat20;
	const float tmat32 = sf * Blmat21;
	const float tmat33 = sf * Blmat22;
	const float tmat21 = cf * -Blmat20;
	const float tmat22 = cf * -Blmat21;
	const float tmat23 = cf * -Blmat22;

	const float gde000 = tmat21 * ee_1 + tmat22 * ee_2 + tmat23 * ee_3;
	const float gde100 = tmat21 * ee0_1 + tmat22 * ee0_2 + tmat23 * ee0_3;
	const float gde010 = tmat31 * ee_1 + tmat32 * ee_2 + tmat33 * ee_3;
	const float gde110 = tmat31 * ee0_1 + tmat32 * ee0_2 + tmat33 * ee0_3;

	po[0] = gde000;  po[1] = gde010;  po[2] = gde020;
	po[3] = gde100;  po[4] = gde110;  po[5] = gde120;
	po[6] = gde001;  po[7] = gde011;  po[8] = gde021;
	po[9] = gde101;  po[10] = gde111; po[11] = gde121;
	po[12] = gde002; po[13] = gde012;
	po[14] = gde102; po[15] = gde112;
	po[16] = ge00;   po[17] = ge01;   po[18] = ge02;
	po[19] = ge10;   po[20] = ge11;   po[21] = ge12;
}

/* the whole former matrix_neo + per-point bright loop for one lightcurve,
   ported from the OpenCL build: ONE THREAD PER POINT, the CUDA_BLOCK_DIM
   threads of the block take the points round-robin. Handles both relative
   (Inrel=1) and absolute (Inrel=0) lightcurves; updates dave/ave/np exactly
   as the old mrqcof_curve1 did.

   Per point, two passes over the facets: the cheap visibility test first
   builds this thread's list of visible facets (all threads walk the facets
   in lockstep, so the CUDA_Nor reads broadcast from constant memory), then
   the division-heavy terms run over that list only (a warp executes them
   max(visible count) times instead of for every facet any lane can see).
   The derivatives w.r.t. the shape coefficients are gathered BRIGHT_GB
   columns per pass over the list, i.e. BRIGHT_GB fma per CUDA_Dsph row
   visit. */
#define BRIGHT_GB 16

__device__ void bright_curve1(freq_context* __restrict__ CUDA_LCC,
	double const* __restrict__ a,
	int Inrel, int Lpoints)
{
	const int tid = threadIdx.x;

	const int nc = CUDA_ncoef0;
	const int ma = CUDA_ma;
	const int nshape = nc - 3;           /* last shape-coefficient row */
	const int nf = CUDA_Numfac;
	const int lnp0 = (*CUDA_LCC).np;
	const int iStart = Inrel + 1;        /* absolute lightcurves keep row 1 */

	/* per-curve invariants and staged facet {n0, n1, n2, area} in shared memory */
	brightshare* __restrict__ bsh = &mrq_share_block()->b;
	double* __restrict__ inv = bsh->inv;
	float4* __restrict__ sh_facet = bsh->facet;
	float4 (* __restrict__ sh_dsph)[4] = bsh->dsph;
	double const* __restrict__ areap = &CUDA_Area[blockIdx.x * CUDA_Numfac1];
	const bool use_sh = (nf < BRIGHT_SH_FAC);

	if (tid == 0)
	{
		inv[0] = a[nc];          /* omega */
		inv[1] = a[nc + 1];
		inv[2] = a[nc + 2];
		inv[3] = a[nc + 3];
		inv[4] = 0;              /* unused (kept for layout clarity) */
		inv[5] = exp(a[ma - 1]); /* Lambert */
		inv[6] = a[ma];          /* Lommel-Seeliger */
		inv[7] = (*CUDA_LCC).Blmat[1][3];
		inv[8] = (*CUDA_LCC).Blmat[3][3];
		inv[9] = (*CUDA_LCC).Blmat[2][1];
		inv[10] = (*CUDA_LCC).Blmat[2][2];
	}
	if (use_sh)
	{
		for (int i = tid + 1; i <= nf; i += CUDA_BLOCK_DIM)
		{
			sh_facet[i] = make_float4(
				CUDA_NorF[i][0], CUDA_NorF[i][1], CUDA_NorF[i][2], (float)areap[i]);
		}
	}
	__syncthreads();
	const float cl = (float)inv[5], cls = (float)inv[6];

	float* __restrict__ dytemp = (*CUDA_LCC).dytemp;
	double* __restrict__ ytemp = (*CUDA_LCC).ytemp;

	/* per-thread visible-facet list (local memory, interleaved per thread,
	   so the same list position is coalesced across a warp) */
	short incl[MAX_N_FAC];
	float dbr[MAX_N_FAC];
	double my_ave = 0.0;

#pragma unroll 1
	for (int jp0 = 1; jp0 <= Lpoints; jp0 += CUDA_BLOCK_DIM)
	{
		const int jp = jp0 + tid;
		const bool active = (jp <= Lpoints);
		int cnt = 0;
		float Scale = 0.0f;
		float* __restrict__ row = dytemp + (size_t)(jp - 1) * DYT_STRIDE;

		if (active)
		{
			float po[GEOM_PT_SIZE];
			bright_point_geometry(lnp0 + jp, inv, po);

#pragma unroll 4
			for (int i = 1; i <= nf; i++)
			{
				const float n0 = CUDA_NorF[i][0], n1 = CUDA_NorF[i][1], n2 = CUDA_NorF[i][2];
				const float lmu = po[16] * n0 + po[17] * n1 + po[18] * n2;
				const float lmu0 = po[19] * n0 + po[20] * n1 + po[21] * n2;
				if ((lmu > (float)TINY) && (lmu0 > (float)TINY))
					incl[cnt++] = (short)i;
			}

			float br = 0.0f;
			float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f, t5 = 0.0f;
#pragma unroll 1
			for (int c = 0; c < cnt; c++)
			{
				const int i = incl[c];
				float n0, n1, n2, ar;
				if (use_sh)
				{
					const float4 f4 = sh_facet[i];
					n0 = f4.x; n1 = f4.y; n2 = f4.z; ar = f4.w;
				}
				else
				{
					n0 = CUDA_NorGF[i][0]; n1 = CUDA_NorGF[i][1]; n2 = CUDA_NorGF[i][2];
					ar = (float)areap[i];
				}
				const float lmu = po[16] * n0 + po[17] * n1 + po[18] * n2;
				const float lmu0 = po[19] * n0 + po[20] * n1 + po[21] * n2;

				const float inv_dnom = 1.0f / (lmu + lmu0);
				const float lmu_lmu0 = lmu * lmu0;
				const float lmu_lmu0_ar = lmu_lmu0 * ar;
				const float s_ar = lmu_lmu0_ar * (cl + cls * inv_dnom);
				br += s_ar;
				dbr[c] = s_ar;     /* == (Darea*s) * g : the Dg fold, see above */
				const float lmu0_dnom = lmu0 * inv_dnom;
				const float dsmu = cls * (lmu0_dnom * lmu0_dnom) + cl * lmu0;
				const float lmu_dnom = lmu * inv_dnom;
				const float dsmu0 = cls * (lmu_dnom * lmu_dnom) + cl * lmu;

				const float sum1 = n0 * po[0] + n1 * po[1] + n2 * po[2];
				const float sum10 = n0 * po[3] + n1 * po[4] + n2 * po[5];
				const float sum2 = n0 * po[6] + n1 * po[7] + n2 * po[8];
				const float sum20 = n0 * po[9] + n1 * po[10] + n2 * po[11];
				const float sum3 = n0 * po[12] + n1 * po[13];
				const float sum30 = n0 * po[14] + n1 * po[15];

				t1 += ar * (dsmu * sum1 + dsmu0 * sum10);
				t2 += ar * (dsmu * sum2 + dsmu0 * sum20);
				t3 += ar * (dsmu * sum3 + dsmu0 * sum30);
				t4 += lmu_lmu0_ar;
				t5 += lmu_lmu0_ar * inv_dnom;
			}

			Scale = po[22];
			const float brf = br;

			/* Ders. of brightness w.r.t. rotation parameters */
			row[nshape + 1] = Scale * t1;
			row[nshape + 2] = Scale * t2;
			row[nshape + 3] = Scale * t3;
			/* Ders. of br. w.r.t. phase function params. */
			row[nc + 1] = brf * po[23];
			row[nc + 2] = brf * po[24];
			row[nc + 3] = brf * po[25];
			/* Ders. of br. w.r.t. cl, cls */
			row[ma - 1] = Scale * t4 * cl;
			row[ma] = Scale * t5;
			/* Scaled brightness (kept in FP64 for residual/chisq accuracy) */
			const double yt = (double)br * (double)Scale;
			ytemp[jp] = yt;
			if (Inrel == 1) my_ave += yt;

			if (!cnt)
			{
				for (int l = iStart; l <= nshape; l++)
					row[l] = 0.0f;
			}
		}

		/* Derivatives of brightness w.r.t. the shape coefficients:
		   When nf < BRIGHT_SH_FAC, cooperatively stage each 16-col slice of CUDA_DsphF
		   into shared memory so divergent per-thread incl[j] gathers hit SMEM at full
		   bandwidth instead of thrashing L1/L2! */
		if (use_sh)
		{
			const int total_f4 = nf * 4;
#pragma unroll 1
			for (int i0 = 0; i0 <= nshape; i0 += BRIGHT_GB)
			{
				for (int idx = tid; idx < total_f4; idx += CUDA_BLOCK_DIM)
				{
					const int fac = (idx >> 2) + 1;
					const int q = idx & 3;
					float4 const* __restrict__ src4 = reinterpret_cast<float4 const*>(&CUDA_DsphF[fac][i0]);
					sh_dsph[fac][q] = __ldg(&src4[q]);
				}
				__syncthreads();

				if (active && cnt)
				{
					float t[BRIGHT_GB];
					{
						const float w = dbr[0];
						const int fi = incl[0];
						const float4 v0 = sh_dsph[fi][0];
						const float4 v1 = sh_dsph[fi][1];
						const float4 v2 = sh_dsph[fi][2];
						const float4 v3 = sh_dsph[fi][3];
						t[0] = w * v0.x; t[1] = w * v0.y; t[2] = w * v0.z; t[3] = w * v0.w;
						t[4] = w * v1.x; t[5] = w * v1.y; t[6] = w * v1.z; t[7] = w * v1.w;
						t[8] = w * v2.x; t[9] = w * v2.y; t[10] = w * v2.z; t[11] = w * v2.w;
						t[12] = w * v3.x; t[13] = w * v3.y; t[14] = w * v3.z; t[15] = w * v3.w;
					}
#pragma unroll 1
					for (int j = 1; j < cnt; j++)
					{
						const float w = dbr[j];
						const int fi = incl[j];
						const float4 v0 = sh_dsph[fi][0];
						const float4 v1 = sh_dsph[fi][1];
						const float4 v2 = sh_dsph[fi][2];
						const float4 v3 = sh_dsph[fi][3];
						t[0] += w * v0.x; t[1] += w * v0.y; t[2] += w * v0.z; t[3] += w * v0.w;
						t[4] += w * v1.x; t[5] += w * v1.y; t[6] += w * v1.z; t[7] += w * v1.w;
						t[8] += w * v2.x; t[9] += w * v2.y; t[10] += w * v2.z; t[11] += w * v2.w;
						t[12] += w * v3.x; t[13] += w * v3.y; t[14] += w * v3.z; t[15] += w * v3.w;
					}
#pragma unroll
					for (int b = 0; b < BRIGHT_GB; b++)
					{
						const int idx = i0 + b;
						if (idx >= iStart && idx <= nshape)
							row[idx] = Scale * t[b];
					}
				}
				__syncthreads();
			}
		}
		else if (active && cnt)
		{
#pragma unroll 1
			for (int i0 = 0; i0 <= nshape; i0 += BRIGHT_GB)
			{
				float t[BRIGHT_GB];
				{
					const float w = dbr[0];
					float4 const* __restrict__ r4 = reinterpret_cast<float4 const*>(&CUDA_DsphF[incl[0]][i0]);
					const float4 v0 = __ldg(&r4[0]);
					const float4 v1 = __ldg(&r4[1]);
					const float4 v2 = __ldg(&r4[2]);
					const float4 v3 = __ldg(&r4[3]);
					t[0] = w * v0.x; t[1] = w * v0.y; t[2] = w * v0.z; t[3] = w * v0.w;
					t[4] = w * v1.x; t[5] = w * v1.y; t[6] = w * v1.z; t[7] = w * v1.w;
					t[8] = w * v2.x; t[9] = w * v2.y; t[10] = w * v2.z; t[11] = w * v2.w;
					t[12] = w * v3.x; t[13] = w * v3.y; t[14] = w * v3.z; t[15] = w * v3.w;
				}
#pragma unroll 1
				for (int j = 1; j < cnt; j++)
				{
					const float w = dbr[j];
					float4 const* __restrict__ r4 = reinterpret_cast<float4 const*>(&CUDA_DsphF[incl[j]][i0]);
					const float4 v0 = __ldg(&r4[0]);
					const float4 v1 = __ldg(&r4[1]);
					const float4 v2 = __ldg(&r4[2]);
					const float4 v3 = __ldg(&r4[3]);
					t[0] += w * v0.x; t[1] += w * v0.y; t[2] += w * v0.z; t[3] += w * v0.w;
					t[4] += w * v1.x; t[5] += w * v1.y; t[6] += w * v1.z; t[7] += w * v1.w;
					t[8] += w * v2.x; t[9] += w * v2.y; t[10] += w * v2.z; t[11] += w * v2.w;
					t[12] += w * v3.x; t[13] += w * v3.y; t[14] += w * v3.z; t[15] += w * v3.w;
				}
#pragma unroll
				for (int b = 0; b < BRIGHT_GB; b++)
				{
					const int idx = i0 + b;
					if (idx >= iStart && idx <= nshape)
						row[idx] = Scale * t[b];
				}
			}
		}
	} /* jp0 */

	/* every thread has read np and written its dytemp/ytemp rows */
	__syncthreads();

	if (Inrel == 1)
	{
		/* Parallel 128-thread reduction of ave (in FP64) using bsh->wcA */
		double wsum = my_ave;
#pragma unroll
		for (int off = 16; off > 0; off >>= 1)
			wsum += __shfl_xor_sync(0xffffffff, wsum, off);
		if ((tid & 31) == 0)
			bsh->wcA[tid >> 5] = wsum;
		__syncthreads();
		if (tid == 0)
		{
			double lave = 0.0;
			for (int w = 0; w < (CUDA_BLOCK_DIM >> 5); w++)
				lave += bsh->wcA[w];
			(*CUDA_LCC).ave = lave;
		}

		/* Parallel 2-threads-per-column reduction of dave[2..ma] (all 128 threads active,
		   100% coalesced reads of dytemp, FP32 inner sum accumulated into FP64) */
		const int col_idx = tid & 63;
		const int half = tid >> 6;
		float s = 0.0f;
		if (col_idx >= 2 && col_idx <= ma)
		{
			float const* __restrict__ col = dytemp + col_idx;
			for (int jp = half; jp < Lpoints; jp += 2)
				s += col[(size_t)jp * DYT_STRIDE];
		}
		float* __restrict__ sh_dave = reinterpret_cast<float*>(bsh->facet);
		if (half == 1) sh_dave[col_idx] = s;
		__syncthreads();
		if (half == 0 && col_idx >= 2 && col_idx <= ma)
			(*CUDA_LCC).dave[col_idx] = (double)s + (double)sh_dave[col_idx];
	}
	if (tid == 0)
		(*CUDA_LCC).np = lnp0 + Lpoints;
}
