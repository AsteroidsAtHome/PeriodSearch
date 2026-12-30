/* slighly changed code from Numerical Recipes
   converted from Mikko's fortran code

   8.11.2006
*/

#include <stdio.h>
#include <stdlib.h>
#include "globals.h"
#include "declarations.h"
#include "constants.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif

/* comment the following line if no YORP */
/*#define YORP*/

double mrqcof(double **x1, double **x2, double x3[], double y[], 
              double sig[], double a[], int ia[], int ma, 
	      double **alpha, double beta[])
{
   int mfit,i,j,k, np, np1, np2, jp, ic;
   int freeidx[MAX_N_PAR+1], nfree, scale_slot;

   double xx1[4], xx2[4],dy,sig2i,wt,dyda[MAX_N_PAR+1], ymod,
          ytemp[POINTS_MAX+1], dytemp[POINTS_MAX+1][MAX_N_PAR+1],
   dave[MAX_N_PAR+1],
   coef, ave = 0, trial_chisq, wght, sw;

   /* N.B. curv and blmatrix called outside bright 
      because output same for all points */
   curv(a);

//   #ifdef YORP
//      blmatrix(a[ma-5-Nphpar],a[ma-4-Nphpar]);
   // #else      
       blmatrix(a[ma-4-Nphpar],a[ma-3-Nphpar]);
//   #endif      

   mfit=0;
   nfree=0;
   scale_slot=-1;
   for (j = 1; j <= ma; j++)
      if (ia[j]) { mfit++; freeidx[nfree++] = j; }
   /* locate the size-scale parameter (index 1) among the free params */
   for (j = 0; j < nfree; j++)
      if (freeidx[j] == 1) { scale_slot = j; break; }
   for(j = 1; j <= mfit; j++)
   {
      for (k = 1; k <= j; k++)
         alpha[j][k]=0;
      beta[j]=0;
   }
   trial_chisq = 0;
   np = 0;
   np1 = 0;
   np2 = 0;

   for (i = 1; i <= Lcurves; i++)
   {
      if (Inrel[i] == 1) /* is the LC relative? */
      {
         ave = 0;
         for (j = 0; j < nfree; j++)
            dave[j]=0;
      }
      for (jp = 1; jp <= Lpoints[i]; jp++)
      {
         np++;
         for (ic = 1; ic <= 3; ic++) /* position vectors */
         {
            xx1[ic] = x1[np][ic];
            xx2[ic] = x2[np][ic];
         }
	    
         if (i < Lcurves) 
            ymod = bright(xx1,xx2,x3[np],a,dyda,ma);
         else
            ymod = conv(jp,dyda,ma);

         ytemp[jp] = ymod;
	    
         if (Inrel[i] == 1)
            ave = ave + ymod;

         /* Store only the free-parameter derivatives, compactly. This keeps
            the per-point derivative row small (cache friendly) and removes
            the gather that previously copied free entries before the
            O(ma^2) accumulation. */
         if (Inrel[i] == 1)
         {
            for (j = 0; j < nfree; j++)
            {
               double d = dyda[freeidx[j]];
               dytemp[jp][j] = d;
               dave[j] += d;
            }
         }
         else
         {
            for (j = 0; j < nfree; j++)
               dytemp[jp][j] = dyda[freeidx[j]];
         }
         /* save lightcurves */
	 
         if (Lastcall == 1) 
	    Yout[np] = ymod;
      } /* jp, lpoints */

    if (Lastcall != 1)
    {
       for (jp = 1; jp <= Lpoints[i]; jp++)
       {
          np1++;
          if (Inrel[i] == 1) 
          {
             double yt = ytemp[jp];
             coef = sig[np1] * Lpoints[i] / ave;
             for (j = 0; j < nfree; j++)
                dytemp[jp][j] = coef * (dytemp[jp][j] - yt * (dave[j] / ave));
             ytemp[jp] = coef * yt;
             /* Set the size scale coeff. deriv. explicitly zero for relative lcurves */
             if (scale_slot >= 0)
                dytemp[jp][scale_slot]=0;
          }
       }

       for (jp = 1; jp <= Lpoints[i]; jp++)
       {
          const double *df = dytemp[jp];
          ymod = ytemp[jp];
          np2++;
          sig2i = 1 / (sig[np2] * sig[np2]);
          wght = Weight[np2];
          sw = sig2i * wght;
          dy = y[np2] - ymod;
          for (j = 0; j < nfree; j++)
          {
             double *arow = alpha[j+1];
             wt = df[j] * sw;
             k = 0;
#ifdef __AVX2__
             {
                const __m256d vwt = _mm256_set1_pd(wt);
                for (; k + 3 <= j; k += 4)
                {
                   __m256d av = _mm256_loadu_pd(&arow[k+1]);
                   av = _mm256_fmadd_pd(vwt, _mm256_loadu_pd(&df[k]), av);
                   _mm256_storeu_pd(&arow[k+1], av);
                }
             }
#endif
             for (; k <= j; k++)
                arow[k+1] += wt * df[k];
             beta[j+1] += dy * wt;
          } /* j */
          trial_chisq = trial_chisq + dy * dy * sw;
         } /* jp */
     } /* Lastcall != 1 */
         
     if ((Lastcall == 1) && (Inrel[i] == 1))
        Sclnw[i] = Scale * Lpoints[i] * sig[np]/ave;

   } /* i,  lcurves */

   for (j = 2; j <= mfit; j++)
      for (k = 1; k <= j-1; k++)
         alpha[k][j] = alpha[j][k];

   return trial_chisq;
}
