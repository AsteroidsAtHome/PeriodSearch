/* rotation matrix and its derivatives 
   converted from Mikko's fortran code

   8.11.2006
*/

#include <math.h>
#include "globals.h"
#include "constants.h"

void matrix(double omg, double t, double tmat[][4], double dtm[][4][4])
{
   double f, cf, sf;
   int j;

   /* phase of rotation */
   f = omg * t + Phi_0;
   f = fmod(f, 2 * PI); /* may give little different results than Mikko's */
   cf = cos(f);
   sf = sin(f);

   /* fmat is a Z-axis rotation:
        [ cf  sf  0 ]
        [-sf  cf  0 ]
        [  0   0  1 ]
      and dfm (d/domg) is:
        [ -t*sf  t*cf  0 ]
        [ -t*cf -t*sf  0 ]
        [   0     0    0 ]
      Exploit the sparsity instead of doing full 3x3x3 products. */
   for (j = 1; j <= 3; j++)
   {
      double b1 = Blmat[1][j], b2 = Blmat[2][j], b3 = Blmat[3][j];
      double d11 = Dblm[1][1][j], d12 = Dblm[1][2][j], d13 = Dblm[1][3][j];
      double d21 = Dblm[2][1][j], d22 = Dblm[2][2][j], d23 = Dblm[2][3][j];

      /* tmat = fmat * Blmat */
      tmat[1][j] = cf * b1 + sf * b2;
      tmat[2][j] = -sf * b1 + cf * b2;
      tmat[3][j] = b3;

      /* dtm[1] = fmat * Dblm[1] */
      dtm[1][1][j] = cf * d11 + sf * d12;
      dtm[1][2][j] = -sf * d11 + cf * d12;
      dtm[1][3][j] = d13;

      /* dtm[2] = fmat * Dblm[2] */
      dtm[2][1][j] = cf * d21 + sf * d22;
      dtm[2][2][j] = -sf * d21 + cf * d22;
      dtm[2][3][j] = d23;

      /* dtm[3] = dfm * Blmat */
      dtm[3][1][j] = -t * sf * b1 + t * cf * b2;
      dtm[3][2][j] = -t * cf * b1 - t * sf * b2;
      dtm[3][3][j] = 0;
   }
}
