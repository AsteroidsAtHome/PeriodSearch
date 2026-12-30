/* computes integrated brightness of all visible and iluminated areas
   and its derivatives

   8.11.2006
*/

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include "globals.h"
#include "declarations.h"
#include "constants.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef __AVX2__
static inline double hsum256_pd(__m256d v)
{
   __m128d lo = _mm256_castpd256_pd128(v);
   __m128d hi = _mm256_extractf128_pd(v, 1);
   __m128d s = _mm_add_pd(lo, hi);
   return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}
#endif

double bright(double ee[], double ee0[], double t, double cg[], double dyda[], int ncoef)
{
   int ncoef0, i, j, k, v, nvis,
       vis[MAX_N_FAC+1];

   double cos_alpha, br, cl, cls, alpha, dnom,
          e[4], e0[4],
          php[N_PHOT_PAR+1], dphp[N_PHOT_PAR+1],
	  dsmu[MAX_N_FAC+1], dsmu0[MAX_N_FAC+1], dbr[MAX_N_FAC+1],
	  de[4][4], de0[4][4], tmat[4][4],
	  dtm[4][4][4];

   ncoef0 = ncoef - 2 - Nphpar;
   cl = exp(cg[ncoef-1]); /* Lambert */
   cls = cg[ncoef];       /* Lommel-Seeliger */
   cos_alpha = dot_product(ee, ee0);
   alpha = acos(cos_alpha);
   for (i = 1; i <= Nphpar; i++)
      php[i] = cg[ncoef0+i];

   phasec(dphp,alpha,php); /* computes also Scale */

   matrix(cg[ncoef0],t,tmat,dtm);

   br = 0;
   /* Directions (and ders.) in the rotating system */
   for (i = 1; i <= 3; i++)
   {
      e[i] = 0;
      e0[i] = 0;
      for (j = 1; j <= 3; j++)
      {
         e[i] = e[i] + tmat[i][j] * ee[j];
         e0[i] = e0[i] + tmat[i][j] * ee0[j];
         de[i][j] = 0;
         de0[i][j] = 0;
         for (k = 1; k <= 3; k++)
	 {
            de[i][j] = de[i][j] + dtm[j][i][k] * ee[k];
            de0[i][j] = de0[i][j] + dtm[j][i][k] * ee0[k];
         }
      }
   } 

   /* Integrated brightness and cl/cls derivatives over all facets.
      Visible facets are collected in vis[] for the derivative loops. */
   {
      double dcl = 0, dcls = 0;
      nvis = 0;
#ifdef __AVX2__
      {
         const __m256d vtiny = _mm256_set1_pd(TINY);
         const __m256d vone  = _mm256_set1_pd(1.0);
         const __m256d vcl   = _mm256_set1_pd(cl);
         const __m256d vcls  = _mm256_set1_pd(cls);
         const __m256d ve1   = _mm256_set1_pd(e[1]);
         const __m256d ve2   = _mm256_set1_pd(e[2]);
         const __m256d ve3   = _mm256_set1_pd(e[3]);
         const __m256d ve01  = _mm256_set1_pd(e0[1]);
         const __m256d ve02  = _mm256_set1_pd(e0[2]);
         const __m256d ve03  = _mm256_set1_pd(e0[3]);
         __m256d vbr   = _mm256_setzero_pd();
         __m256d vdcl  = _mm256_setzero_pd();
         __m256d vdcls = _mm256_setzero_pd();
         i = 1;
         for (; i + 3 <= Numfac; i += 4)
         {
            __m256d n1 = _mm256_loadu_pd(&NorT[1][i]);
            __m256d n2 = _mm256_loadu_pd(&NorT[2][i]);
            __m256d n3 = _mm256_loadu_pd(&NorT[3][i]);
            __m256d mui  = _mm256_fmadd_pd(ve3, n3,
                              _mm256_fmadd_pd(ve2, n2, _mm256_mul_pd(ve1, n1)));
            __m256d mu0i = _mm256_fmadd_pd(ve03, n3,
                              _mm256_fmadd_pd(ve02, n2, _mm256_mul_pd(ve01, n1)));
            __m256d mask = _mm256_and_pd(_mm256_cmp_pd(mui, vtiny, _CMP_GT_OQ),
                                         _mm256_cmp_pd(mu0i, vtiny, _CMP_GT_OQ));
            /* mask is all-ones/zero; convert to 1.0/0.0 for arithmetic */
            __m256d mask_val = _mm256_and_pd(mask, vone);
            __m256d dnom = _mm256_add_pd(mui, mu0i);
            __m256d dnom_safe = _mm256_blendv_pd(vone, dnom, mask);
            __m256d inv = _mm256_div_pd(vone, dnom_safe);
            __m256d mprod = _mm256_mul_pd(mui, mu0i);
            __m256d si = _mm256_mul_pd(mprod, _mm256_fmadd_pd(vcls, inv, vcl));
            __m256d ai = _mm256_loadu_pd(&Area[i]);
            __m256d darea = _mm256_loadu_pd(&Darea[i]);
            __m256d msi = _mm256_mul_pd(mask_val, si);
            vbr = _mm256_fmadd_pd(ai, msi, vbr);
            __m256d r0 = _mm256_mul_pd(mu0i, inv);
            __m256d r1 = _mm256_mul_pd(mui, inv);
            __m256d ds  = _mm256_fmadd_pd(vcls, _mm256_mul_pd(r0, r0),
                                          _mm256_mul_pd(vcl, mu0i));
            __m256d ds0 = _mm256_fmadd_pd(vcls, _mm256_mul_pd(r1, r1),
                                          _mm256_mul_pd(vcl, mui));
            /* store masked ds/ds0 so the rotation loop can run over all
               facets without a visibility branch */
            _mm256_storeu_pd(&dsmu[i], _mm256_mul_pd(mask_val, ds));
            _mm256_storeu_pd(&dsmu0[i], _mm256_mul_pd(mask_val, ds0));
            _mm256_storeu_pd(&dbr[i], _mm256_mul_pd(darea, msi));
            vdcl  = _mm256_fmadd_pd(mask_val, _mm256_mul_pd(mprod, ai), vdcl);
            vdcls = _mm256_fmadd_pd(mask_val,
                        _mm256_mul_pd(_mm256_mul_pd(ai, mprod), inv), vdcls);
            int m = _mm256_movemask_pd(mask);
            if (m & 1) vis[nvis++] = i;
            if (m & 2) vis[nvis++] = i + 1;
            if (m & 4) vis[nvis++] = i + 2;
            if (m & 8) vis[nvis++] = i + 3;
         }
         br   += hsum256_pd(vbr);
         dcl  += hsum256_pd(vdcl);
         dcls += hsum256_pd(vdcls);
         /* remainder facets */
         for (; i <= Numfac; i++)
         {
            double n1 = Nor[i][1], n2 = Nor[i][2], n3 = Nor[i][3];
            double mui  = e[1]  * n1 + e[2]  * n2 + e[3]  * n3;
            double mu0i = e0[1] * n1 + e0[2] * n2 + e0[3] * n3;
            if ((mui > TINY) && (mu0i > TINY))
            {
               double ai = Area[i];
               double inv, r0, r1, si, mprod, ds, ds0;
               vis[nvis++] = i;
               dnom = mui + mu0i;
               inv = 1.0 / dnom;
               mprod = mui * mu0i;
               si = mprod * (cl + cls * inv);
               br = br + ai * si;
               r0 = mu0i * inv;
               r1 = mui * inv;
               ds  = cls * r0 * r0 + cl * mu0i;
               ds0 = cls * r1 * r1 + cl * mui;
               dsmu[i] = ds;
               dsmu0[i] = ds0;
               dbr[i] = Darea[i] * si;
               dcl  += mprod * ai;
               dcls += ai * mprod * inv;
            }
         }
      }
#else
      for (i = 1; i <= Numfac; i++)
      {
         double n1 = Nor[i][1], n2 = Nor[i][2], n3 = Nor[i][3];
         double mui  = e[1]  * n1 + e[2]  * n2 + e[3]  * n3;
         double mu0i = e0[1] * n1 + e0[2] * n2 + e0[3] * n3;
         if ((mui > TINY) && (mu0i > TINY))
         {
            double ai = Area[i];
            double inv, r0, r1, si, mprod, ds, ds0;
            vis[nvis++] = i;
            dnom = mui + mu0i;
            inv = 1.0 / dnom;
            mprod = mui * mu0i;
            si = mprod * (cl + cls * inv);
            br = br + ai * si;
            r0 = mu0i * inv;
            r1 = mui * inv;
            ds  = cls * r0 * r0 + cl * mu0i;
            ds0 = cls * r1 * r1 + cl * mui;
            dsmu[i] = ds;
            dsmu0[i] = ds0;
            dbr[i] = Darea[i] * si;
            dcl  += mprod * ai;
            dcls += ai * mprod * inv;
         }
      }
#endif

      /* Derivatives of brightness w.r.t. g-coeffs.
         Iterate over visible facets in the outer loop so Dg[j][i] is read
         contiguously (row-major) and the inner loop can be vectorized.
         (Pass three: a blocked coefficient-outer variant was tried but was
         slower -- it broke the sequential Dg prefetch while dyda already
         fits in L1, so the contiguous facet-outer form is kept.) */
      {
         int ng = ncoef0 - 3;
         for (i = 1; i <= ng; i++)
            dyda[i] = 0;
         for (v = 0; v < nvis; v++)
         {
            j = vis[v];
            double dbrj = dbr[j];
            const double *Dgj = Dg[j];
            for (i = 1; i <= ng; i++)
               dyda[i] += dbrj * Dgj[i];
         }
         for (i = 1; i <= ng; i++)
            dyda[i] *= Scale;
      }

      /* Ders. of brightness w.r.t. rotation parameters */
      {
         double acc1 = 0, acc2 = 0, acc3 = 0;
#ifdef __AVX2__
         {
            const __m256d d11 = _mm256_set1_pd(de[1][1]),  d21 = _mm256_set1_pd(de[2][1]),  d31 = _mm256_set1_pd(de[3][1]);
            const __m256d d12 = _mm256_set1_pd(de[1][2]),  d22 = _mm256_set1_pd(de[2][2]),  d32 = _mm256_set1_pd(de[3][2]);
            const __m256d d13 = _mm256_set1_pd(de[1][3]),  d23 = _mm256_set1_pd(de[2][3]),  d33 = _mm256_set1_pd(de[3][3]);
            const __m256d e11 = _mm256_set1_pd(de0[1][1]), e21 = _mm256_set1_pd(de0[2][1]), e31 = _mm256_set1_pd(de0[3][1]);
            const __m256d e12 = _mm256_set1_pd(de0[1][2]), e22 = _mm256_set1_pd(de0[2][2]), e32 = _mm256_set1_pd(de0[3][2]);
            const __m256d e13 = _mm256_set1_pd(de0[1][3]), e23 = _mm256_set1_pd(de0[2][3]), e33 = _mm256_set1_pd(de0[3][3]);
            __m256d vacc1 = _mm256_setzero_pd();
            __m256d vacc2 = _mm256_setzero_pd();
            __m256d vacc3 = _mm256_setzero_pd();
            int ii = 1;
            for (; ii + 3 <= Numfac; ii += 4)
            {
               __m256d n1 = _mm256_loadu_pd(&NorT[1][ii]);
               __m256d n2 = _mm256_loadu_pd(&NorT[2][ii]);
               __m256d n3 = _mm256_loadu_pd(&NorT[3][ii]);
               __m256d ai = _mm256_loadu_pd(&Area[ii]);
               __m256d ds = _mm256_loadu_pd(&dsmu[ii]);
               __m256d ds0 = _mm256_loadu_pd(&dsmu0[ii]);
               __m256d sum, sum0;
               sum  = _mm256_fmadd_pd(n3, d31, _mm256_fmadd_pd(n2, d21, _mm256_mul_pd(n1, d11)));
               sum0 = _mm256_fmadd_pd(n3, e31, _mm256_fmadd_pd(n2, e21, _mm256_mul_pd(n1, e11)));
               vacc1 = _mm256_fmadd_pd(ai, _mm256_fmadd_pd(ds, sum, _mm256_mul_pd(ds0, sum0)), vacc1);
               sum  = _mm256_fmadd_pd(n3, d32, _mm256_fmadd_pd(n2, d22, _mm256_mul_pd(n1, d12)));
               sum0 = _mm256_fmadd_pd(n3, e32, _mm256_fmadd_pd(n2, e22, _mm256_mul_pd(n1, e12)));
               vacc2 = _mm256_fmadd_pd(ai, _mm256_fmadd_pd(ds, sum, _mm256_mul_pd(ds0, sum0)), vacc2);
               sum  = _mm256_fmadd_pd(n3, d33, _mm256_fmadd_pd(n2, d23, _mm256_mul_pd(n1, d13)));
               sum0 = _mm256_fmadd_pd(n3, e33, _mm256_fmadd_pd(n2, e23, _mm256_mul_pd(n1, e13)));
               vacc3 = _mm256_fmadd_pd(ai, _mm256_fmadd_pd(ds, sum, _mm256_mul_pd(ds0, sum0)), vacc3);
            }
            acc1 = hsum256_pd(vacc1);
            acc2 = hsum256_pd(vacc2);
            acc3 = hsum256_pd(vacc3);
            for (; ii <= Numfac; ii++)
            {
               double n1 = Nor[ii][1], n2 = Nor[ii][2], n3 = Nor[ii][3];
               double ai = Area[ii], ds = dsmu[ii], ds0 = dsmu0[ii];
               double sum, sum0;
               sum  = n1 * de[1][1]  + n2 * de[2][1]  + n3 * de[3][1];
               sum0 = n1 * de0[1][1] + n2 * de0[2][1] + n3 * de0[3][1];
               acc1 += ai * (ds * sum + ds0 * sum0);
               sum  = n1 * de[1][2]  + n2 * de[2][2]  + n3 * de[3][2];
               sum0 = n1 * de0[1][2] + n2 * de0[2][2] + n3 * de0[3][2];
               acc2 += ai * (ds * sum + ds0 * sum0);
               sum  = n1 * de[1][3]  + n2 * de[2][3]  + n3 * de[3][3];
               sum0 = n1 * de0[1][3] + n2 * de0[2][3] + n3 * de0[3][3];
               acc3 += ai * (ds * sum + ds0 * sum0);
            }
         }
#else
         for (v = 0; v < nvis; v++)
         {
            double n1, n2, n3, ai, ds, ds0, sum, sum0;
            i = vis[v];
            n1 = Nor[i][1]; n2 = Nor[i][2]; n3 = Nor[i][3];
            ai = Area[i];
            ds = dsmu[i]; ds0 = dsmu0[i];
            sum  = n1 * de[1][1]  + n2 * de[2][1]  + n3 * de[3][1];
            sum0 = n1 * de0[1][1] + n2 * de0[2][1] + n3 * de0[3][1];
            acc1 += ai * (ds * sum + ds0 * sum0);
            sum  = n1 * de[1][2]  + n2 * de[2][2]  + n3 * de[3][2];
            sum0 = n1 * de0[1][2] + n2 * de0[2][2] + n3 * de0[3][2];
            acc2 += ai * (ds * sum + ds0 * sum0);
            sum  = n1 * de[1][3]  + n2 * de[2][3]  + n3 * de[3][3];
            sum0 = n1 * de0[1][3] + n2 * de0[2][3] + n3 * de0[3][3];
            acc3 += ai * (ds * sum + ds0 * sum0);
         }
#endif
         dyda[ncoef0-3+1] = Scale * acc1;
         dyda[ncoef0-3+2] = Scale * acc2;
         dyda[ncoef0-3+3] = Scale * acc3;
      }

      /* Ders. of br. w.r.t. phase function params. */
      for (i = 1; i <= Nphpar; i++)
         dyda[ncoef0+i] = br * dphp[i];

      /* Ders. of br. w.r.t. cl, cls */
      dyda[ncoef-1] = Scale * dcl * cl;
      dyda[ncoef]   = Scale * dcls;
   }

   /* Scaled brightness */
   br *= Scale;
   
   return(br);
}
