/* Areas and normals of the triangulated Gaussian image sphere 

   8.11.2006
*/

#include <math.h>
#include "globals.h"
#include "declarations.h"

void areanorm(double t[], double f[], int ndir, int nfac, int **ifp, double at[], double af[])
{
   int i, j;	  

   double  st, clen2, clen;

   double c[4], vx[4], vy[4], vz[4],
          *x, *y, *z;

   x = vector_double(ndir);
   y = vector_double(ndir);
   z = vector_double(ndir);
   
   for (i = 1; i <= ndir; i++)
   {
      st = sin(t[i]);
      x[i] = st * cos(f[i]);
      y[i] = st * sin(f[i]);
      z[i] = cos(t[i]);
   }
   for (i = 1; i <= nfac; i++)
   {
      /* vectors of triangle edges */
      for (j = 2; j <= 3; j++)
      {
         vx[j] = x[ifp[i][j]] - x[ifp[i][1]];
         vy[j] = y[ifp[i][j]] - y[ifp[i][1]];
         vz[j] = z[ifp[i][j]] - z[ifp[i][1]];
      }
      /* The cross product for each triangle */
      c[1] = vy[2] * vz[3] - vy[3] * vz[2];
      c[2] = vz[2] * vx[3] - vz[3] * vx[2];
      c[3] = vx[2] * vy[3] - vx[3] * vy[2];
      /* Areas (on the unit sphere) and normals */
      clen2 = c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
      clen = sqrt(clen2);
      /* normal */
      Nor[i][1] = c[1] / clen;
      Nor[i][2] = c[2] / clen;
      Nor[i][3] = c[3] / clen;
      /* transposed copy for contiguous SIMD access in bright() */
      NorT[1][i] = Nor[i][1];
      NorT[2][i] = Nor[i][2];
      NorT[3][i] = Nor[i][3];
      /* direction angles of normal */
      at[i] = acos(Nor[i][3]);
      af[i] = atan2(Nor[i][2], Nor[i][1]);
      /* triangle area */
      Darea[i]= 0.5 * clen;
   }
   
   deallocate_vector((void *) x);
   deallocate_vector((void *) y);
   deallocate_vector((void *) z);
}

