/* Linear solve for the Levenberg-Marquardt normal equations.

   Pass three: replaced the full-pivot Gauss-Jordan elimination (O(n^3)
   elimination plus an O(n^3/2) branchy full-pivot search) with a scaled
   partial-pivot LU decomposition plus forward/back substitution
   (O(n^3/3) work, no full-matrix pivot search). The matrix is the
   diagonal-boosted LM Hessian, which is well conditioned, so partial
   pivoting is sufficient. Error semantics are preserved:
     return 1 -> singular matrix,
     return 2 -> zero pivot,
     return 0 -> success (solution in b[]).
   The caller (mrqmin) fully overwrites the matrix on the next mrqcof
   call, so leaving it in LU-factored form is safe. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "declarations.h"
#include "constants.h"

int gauss_errc(double **a, int n, double b[])
{
	int indx[MAX_N_PAR+1];
	double vv[MAX_N_PAR+1];
	int i, j, k, imax;
	double big, dum, sum;

	/* scaled row norms for implicit pivoting */
	for (i = 1; i <= n; i++)
	{
		double *ai = a[i];
		big = 0.0;
		for (j = 1; j <= n; j++)
		{
			double t = fabs(ai[j]);
			if (t > big) big = t;
		}
		if (big == 0.0) return(1); /* singular */
		vv[i] = 1.0 / big;
	}

	/* LU decomposition with scaled partial pivoting */
	for (j = 1; j <= n; j++)
	{
		for (i = 1; i < j; i++)
		{
			double *ai = a[i];
			sum = ai[j];
			for (k = 1; k < i; k++) sum -= ai[k] * a[k][j];
			ai[j] = sum;
		}
		big = 0.0;
		imax = j;
		for (i = j; i <= n; i++)
		{
			double *ai = a[i];
			sum = ai[j];
			for (k = 1; k < j; k++) sum -= ai[k] * a[k][j];
			ai[j] = sum;
			dum = vv[i] * fabs(sum);
			if (dum >= big) { big = dum; imax = i; }
		}
		if (j != imax)
		{
			double *ar = a[imax], *ac = a[j];
			for (k = 1; k <= n; k++)
			{
				dum = ar[k]; ar[k] = ac[k]; ac[k] = dum;
			}
			vv[imax] = vv[j];
		}
		indx[j] = imax;
		if (a[j][j] == 0.0) return(2); /* zero pivot */
		if (j != n)
		{
			dum = 1.0 / a[j][j];
			for (i = j + 1; i <= n; i++) a[i][j] *= dum;
		}
	}

	/* forward substitution (Ly = Pb) */
	{
		int ii = 0;
		for (i = 1; i <= n; i++)
		{
			int ip = indx[i];
			sum = b[ip];
			b[ip] = b[i];
			if (ii)
			{
				double *ai = a[i];
				for (j = ii; j <= i - 1; j++) sum -= ai[j] * b[j];
			}
			else if (sum) ii = i;
			b[i] = sum;
		}
	}
	/* back substitution (Ux = y) */
	for (i = n; i >= 1; i--)
	{
		double *ai = a[i];
		sum = b[i];
		for (j = i + 1; j <= n; j++) sum -= ai[j] * b[j];
		b[i] = sum / ai[i];
	}
	return(0);
}
