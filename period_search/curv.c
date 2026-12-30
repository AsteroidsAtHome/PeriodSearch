/* Curvature function (and hence facet area) from Laplace series 

   8.11.2006
*/

#include <math.h>
#include <stdlib.h>
#include "globals.h"
#include "constants.h"

/* Pass four: Dg is stored as pointer-rows with a runtime stride of Ncoef+1
   (the actual number of g-coefficients) instead of a fixed MAX_G_PAR-wide
   row. This packs the matrix densely so the dominant g-coefficient product
   in bright() reads a small, L2-resident working set. The block is allocated
   lazily here because curv() always runs before bright()/conv() (via mrqcof)
   and knows both Numfac and Ncoef. The Dg[i][k] indexing used by curv,
   bright and conv is unchanged. */
static double *Dg_block = NULL;
static int Dg_fac = 0, Dg_stride = 0;

static void ensure_Dg(void)
{
   int stride = Ncoef + 1;
   int i;
   if (Dg_block != NULL && Dg_fac == Numfac && Dg_stride == stride)
      return;
   free(Dg_block);
   Dg_fac = Numfac;
   Dg_stride = stride;
   Dg_block = (double *) malloc((size_t)(Numfac + 1) * stride * sizeof(double));
   for (i = 0; i <= Numfac; i++)
      Dg[i] = Dg_block + (size_t)i * stride;
}

void curv(double cg[])
{
   int i, m, n, l, k;
   
   double fsum,
          g[MAX_N_FAC];

   ensure_Dg();
   
   for (i = 1; i <= Numfac; i++)
   {
      double gi = 0;
      n = 0;
      /* m = 0 term (no sine part) */
      {
         double fci = Fc[i][0];
         for (l = 0; l <= Lmax; l++)
         {
            n++;
            gi += Pleg[i][l][0] * (cg[n] * fci);
         }
      }
      /* m > 0 terms */
      for (m = 1; m <= Mmax; m++)
      {
         double fci = Fc[i][m], fsi = Fs[i][m];
         for (l = m; l <= Lmax; l++)
         {
            n++;
            fsum = cg[n] * fci;
            n++;
            fsum = fsum + cg[n] * fsi;
            gi = gi + Pleg[i][l][m] * fsum;
         }
      }
      g[i] = exp(gi);
      Area[i] = Darea[i] * g[i];
      for (k = 1; k <= n; k++)
         Dg[i][k] = g[i] * Dsph[i][k];
   }

}
