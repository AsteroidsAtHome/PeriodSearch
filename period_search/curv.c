/* Curvature function (and hence facet area) from Laplace series 

   8.11.2006
*/

#include <math.h>
#include "globals.h"
#include "constants.h"

void curv(double cg[])
{
   int i, m, n, l, k;
   
   double fsum,
          g[MAX_N_FAC];
   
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
