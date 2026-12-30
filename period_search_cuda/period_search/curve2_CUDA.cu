//#ifndef __CUDACC__
//#define __CUDACC__
//#endif

#include <stdio.h>
#include <stdlib.h>
#include "globals_CUDA.h"
#include "declarations_CUDA.h"
//#include <cuda_runtime.h>
#include <device_launch_parameters.h>

/* 2026 rewrite: the normal equations are accumulated once per CURVE2_K-point
   tile (a rank-K update computed from shared memory) instead of once per data
   point. The old code did, for every point, a read-modify-write sweep of the
   whole triangular alpha matrix in global memory - by far the largest memory
   stream of the application after Dg. Staging reads dytemp coalesced (it is
   stored transposed, see bright.cu) and the relative-lightcurve
   renormalization is folded into the staging, which removes one more full
   read+write pass over dytemp.

   One block of CUDA_BLOCK_DIM threads per context, laid out as in the
   OpenCL build (flattened triangle, W = T * s2w staged once per tile, beta
   rows spread over the threads). The original MrqcofCurve2's absolute
   (ia[1]!=0) and relative (ia[1]==0) address arithmetic is reproduced
   element for element; within a tile only the summation order over
   the K points changes (a+b+c+d... becomes one fused sum), which is the usual
   reordering freedom.

   T[p][l] holds the staged dyda of point p, 1-based parameter row l. Tiles
   past the end of the lightcurve are zero-filled so they add exact zeros. */

__device__ void MrqcofCurve2(freq_context* CUDA_LCC, double* alpha, double beta[], int inrel, int lpoints)
{
  const int tid = threadIdx.x;
  curve2share* __restrict__ shw = curve2_share_block();
  float (* __restrict__ T)[DYT_STRIDE + 1] = shw->T;
  float (* __restrict__ W)[DYT_STRIDE + 1] = shw->W;
  double* __restrict__ s2w = shw->s2w;
  double* __restrict__ dys = shw->dy;
  float* __restrict__ s2w_f = shw->s2w_f;
  float* __restrict__ dws_f = shw->dws_f;
  float* __restrict__ coef_f = shw->coef_f;
  float* __restrict__ coef1_f = shw->coef1_f;

  const int ma = CUDA_ma;
  const int mfit1 = CUDA_mfit1;
  const int lastone = CUDA_lastone, lastma = CUDA_lastma;
  float* __restrict__ dytemp = (*CUDA_LCC).dytemp;
  double* __restrict__ ytemp = (*CUDA_LCC).ytemp;

  const int lnp1base = (*CUDA_LCC).np1;
  const int lnp2base = (*CUDA_LCC).np2;
  const double ave = (*CUDA_LCC).ave;
  const double inv_ave = inrel ? (1.0 / ave) : 0.0;
  double ltrial_chisq = (*CUDA_LCC).trial_chisq;

  const int o = CUDA_ia[1] ? 0 : 1;
  const int n = lastone - o;
  const int E = n * (n + 1) / 2;

  /* Register-resident accumulators for this thread's assigned triangle entries
     (E <= 63*64/2 = 2016 -> at most 16 entries per thread for BLOCK_DIM=128)
     and beta entry (n <= 63 < 128 -> at most 1 entry per thread).
     Eliminates all per-tile global-memory read-modify-write sweeps of alpha/beta! */
  double reg_acc[16];
#pragma unroll
  for (int s = 0; s < 16; s++) reg_acc[s] = 0.0;
  double reg_beta = 0.0;

  /* this thread's first (L, M) pair of the flattened triangle */
  int L0 = 1, M0 = tid + 1;
  while (M0 > L0) { M0 -= L0; L0++; }

#pragma unroll 1
  for (int jp0 = 1; jp0 <= lpoints; jp0 += CURVE2_K)
    {
      int P = lpoints - jp0 + 1;
      if (P > CURVE2_K) P = CURVE2_K;

      /* ---- per-point scalars computed ONCE per point in FP64 ---- */
      if (tid < CURVE2_K)
	{
	  const int p = tid;
	  double s2wv = 0.0, dyv = 0.0;
	  float cf = 0.0f, cf1 = 0.0f;
	  if (p < P)
	    {
	      const int jp = jp0 + p;
	      const int lnp2 = lnp2base + jp;
	      double ymod;
	      if (inrel)
		{
		  const double yytmp = ytemp[jp];
		  const double coef = CUDA_sig[lnp1base + jp] * lpoints * inv_ave;
		  const double coef1 = yytmp * inv_ave;
		  ymod = coef * yytmp;
		  cf = (float)coef;
		  cf1 = (float)coef1;
		}
	      else
		ymod = ytemp[jp];
	      const double sigv = CUDA_sig[lnp2];
	      const double sig2i = 1.0 / (sigv * sigv);
	      const double wght = CUDA_Weight[lnp2];
	      dyv = CUDA_brightness[lnp2] - ymod;
	      s2wv = sig2i * wght;
	    }
	  s2w[p] = s2wv;
	  dys[p] = dyv;
	  s2w_f[p] = (float)s2wv;
	  dws_f[p] = (float)(dyv * s2wv);
	  coef_f[p] = cf;
	  coef1_f[p] = cf1;
	}
      __syncthreads();

      /* ---- stage the FP32 tile (T and W together in one pass!) ---- */
#pragma unroll 1
      for (int e = tid; e < CURVE2_K * DYT_STRIDE; e += CUDA_BLOCK_DIM)
	{
	  const int p = e / DYT_STRIDE;
	  const int c = e - p * DYT_STRIDE;
	  float r = 0.0f;
	  if (p < P)
	    {
	      const int jp = jp0 + p;
	      float const* __restrict__ row = dytemp + (size_t)(jp - 1) * DYT_STRIDE;
	      if (inrel)
		{
		  if (c >= 2 && c <= ma)
		    {
		      r = coef_f[p] * (row[c] - coef1_f[p] * (float)(*CUDA_LCC).dave[c]);
		    }
		}
	      else if (c >= 1 && c <= ma)
		r = row[c];
	    }
	  T[p][c] = r;
	  W[p][c] = r * s2w_f[p];
	}
      __syncthreads();

      /* ---- rank-K update of the main triangle in FP32, accumulated into FP64 registers ---- */
      {
	int Lr = L0, Mr = M0;
	int slot = 0;
#pragma unroll 1
	for (int e = tid; e < E; e += CUDA_BLOCK_DIM, slot++)
	  {
	    float acc = 0.0f;
#pragma unroll
	    for (int p = 0; p < CURVE2_K; p++)
	      acc += W[p][Lr + o] * T[p][Mr + o];
	    reg_acc[slot] += (double)acc;

	    Mr += CUDA_BLOCK_DIM;
	    while (Mr > Lr) { Mr -= Lr; Lr++; }
	  }
      }
      /* beta row in register (n <= 63 < 128) */
      if (tid < n)
	{
	  const int Lb = tid + 1;
	  float b = 0.0f;
#pragma unroll
	  for (int p = 0; p < CURVE2_K; p++)
	    b += dws_f[p] * T[p][Lb + o];
	  reg_beta += (double)b;
	}

      /* ---- gated tail rows (lastone < l <= lastma) ---- */
      {
	int j = n;
#pragma unroll 1
	for (int l = lastone + 1; l <= lastma; l++)
	  {
	    if (!CUDA_ia[l]) continue;
	    j++;
	    double* __restrict__ alphrow = alpha + j * mfit1;
#pragma unroll 1
	    for (int Mt = 1 + tid; Mt <= n; Mt += CUDA_BLOCK_DIM)
	      {
		float acc = 0.0f;
#pragma unroll
		for (int p = 0; p < CURVE2_K; p++)
		  acc += W[p][l] * T[p][Mt + o];
		alphrow[Mt] = alphrow[Mt] + (double)acc;
	      }
	    if (tid == 0)
	      {
		int k = n;
		for (int m = lastone + 1; m <= l; m++)
		  {
		    if (CUDA_ia[m])
		      {
			k++;
			float acc = 0.0f;
#pragma unroll
			for (int p = 0; p < CURVE2_K; p++)
			  acc += W[p][l] * T[p][m];
			alphrow[k] = alphrow[k] + (double)acc;
		      }
		  }
		float b = 0.0f;
#pragma unroll
		for (int p = 0; p < CURVE2_K; p++)
		  b += dws_f[p] * T[p][l];
		beta[j] = beta[j] + (double)b;
	      }
	  }
      }

      /* chi-square: kept strictly in FP64 */
      if (tid == 0)
	{
	  for (int p = 0; p < P; p++)
	    ltrial_chisq = ltrial_chisq + dys[p] * dys[p] * s2w[p];
	}

      if (jp0 + CURVE2_K <= lpoints)
	__syncthreads();
    } /* jp0 */

  /* Flush register-resident alpha & beta accumulators to global memory ONCE per lightcurve */
  {
    int Lr = L0, Mr = M0;
    int slot = 0;
#pragma unroll 1
    for (int e = tid; e < E; e += CUDA_BLOCK_DIM, slot++)
      {
	alpha[Lr * mfit1 + Mr] = alpha[Lr * mfit1 + Mr] + reg_acc[slot];
	Mr += CUDA_BLOCK_DIM;
	while (Mr > Lr) { Mr -= Lr; Lr++; }
      }
  }
  if (tid < n)
    beta[tid + 1] = beta[tid + 1] + reg_beta;

  if (tid == 0)
    {
      (*CUDA_LCC).np1 = lnp1base + lpoints;
      (*CUDA_LCC).np2 = lnp2base + lpoints;
      (*CUDA_LCC).trial_chisq = ltrial_chisq;
    }
}


__global__ void CudaCalculateIter1Mrqcof1Curve2(const int inrel, const int lpoints)
{
  const auto CUDA_LCC = &CUDA_CC[blockIdx.x];

  if ((*CUDA_LCC).isInvalid) return;

  if (!(*CUDA_LCC).isNiter) return;

  if (!(*CUDA_LCC).isAlamda) return;

  MrqcofCurve2(CUDA_LCC, (*CUDA_LCC).alpha, (*CUDA_LCC).beta, inrel, lpoints);
}

__global__ void CudaCalculateIter1Mrqcof2Curve2(const int inrel, const int lpoints)
{
  const auto CUDA_LCC = &CUDA_CC[blockIdx.x];

  if ((*CUDA_LCC).isInvalid) return;

  if (!(*CUDA_LCC).isNiter) return;

  MrqcofCurve2(CUDA_LCC, (*CUDA_LCC).covar, (*CUDA_LCC).da, inrel, lpoints);
}
