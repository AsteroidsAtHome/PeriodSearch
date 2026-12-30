#define SWAP(a,b) {temp=(a);(a)=(b);(b)=temp;}

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "declarations.h"
#include "constants.h"


int gauss_errc(double **a, int n, double b[])
{
	int indxc[MAX_N_PAR+1], indxr[MAX_N_PAR+1], ipiv[MAX_N_PAR+1];
	int i,icol=0,irow=0,j,k,l,ll;
	double big,dum,pivinv,temp;

	for (j=1;j<=n;j++) ipiv[j]=0;
	for (i=1;i<=n;i++) {
		big=0.0;
		for (j=1;j<=n;j++)
			if (ipiv[j] != 1) {
				double *aj = a[j];
				for (k=1;k<=n;k++) {
					if (ipiv[k] == 0) {
						double v = fabs(aj[k]);
						if (v >= big) {
							big=v;
							irow=j;
							icol=k;
						}
					} else if (ipiv[k] > 1) {
						return(1);
					}
				}
			}
		++(ipiv[icol]);
		if (irow != icol) {
			double *arow = a[irow], *acol = a[icol];
			for (l=1;l<=n;l++) SWAP(arow[l],acol[l])
			SWAP(b[irow],b[icol])
		}
		indxr[i]=irow;
		indxc[i]=icol;
		if (a[icol][icol] == 0.0) {
			return(2);
		}
		pivinv=1.0/a[icol][icol];
		a[icol][icol]=1.0;
		{
			double *acol = a[icol];
			for (l=1;l<=n;l++) acol[l] *= pivinv;
		}
		b[icol] *= pivinv;
		{
			double *acol = a[icol];
			double bcol = b[icol];
			for (ll=1;ll<=n;ll++)
				if (ll != icol) {
					double *arow = a[ll];
					dum=arow[icol];
					arow[icol]=0.0;
					for (l=1;l<=n;l++) arow[l] -= acol[l]*dum;
					b[ll] -= bcol*dum;
				}
		}
	}
	for (l=n;l>=1;l--) {
		if (indxr[l] != indxc[l])
			for (k=1;k<=n;k++)
				SWAP(a[k][indxr[l]],a[k][indxc[l]]);
	}
	return(0);
}
#undef SWAP
/* from Numerical Recipes */
