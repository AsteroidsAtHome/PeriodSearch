// ReSharper disable CppInconsistentNaming
#pragma once

#include <cstddef>
#include <vector>
#include <immintrin.h>
#include "CalcStrategy.hpp"
#include "constants.h"
#include "arrayHelpers.hpp"

#ifndef CSA5
#define CSA5

class CalcStrategyAvx512 final : public CalcStrategy
{
public:
#if defined _WIN32
#pragma warning(disable:26495)
#endif

	CalcStrategyAvx512() = default;

	void mrqcof(std::vector<std::vector<double>>& x1, std::vector<std::vector<double>>& x2, std::vector<double>& x3, std::vector<double>& y,
		std::vector<double>& sig, std::vector<double>& a, std::vector<int>& ia, int ma,
		std::vector<double>& beta_out, int mfit, int lastone, int lastma, double& trial_chisq, globals& gl_in, const bool isCovar) override;

	void bright(double t, std::vector<double>& cg, int ncoef, globals &gl_in) override;

	void conv(int nc, int ma, globals &gl_in) override;

	void curv(std::vector<double>& cg, globals &gl_in) override;

	void gauss_errc(struct globals& gl_in, const int n, std::vector<double>& b, int &error) override;

private:
	void ensure_dsph_compact();
	void ensure_alpha_cache(const std::vector<std::vector<double>>& x1, const std::vector<std::vector<double>>& x2, int total_pts);

	void bright_single(double t, const double* ee, const double* ee0, double alpha_val,
		double omg, double cl_val, double cls_val, const double* php_in,
		double inv_p2, double p1_inv_p2_sq, int ncoef,
		double& ymod_out, double* dyda_out, globals& gl_in);

	void bright_batch4(const double t[4], const double* ee[4], const double* ee0[4], const double alpha_val[4],
		double omg, double cl_val, double cls_val, const double* php_in,
		double inv_p2, double p1_inv_p2_sq, int ncoef,
		double ymod_out[4], double* dyda_out[4], globals& gl_in);

	AlignedInnerVector dsph_compact;
	int dsph_stride = 0;
	int dsph_numfac = 0;
	int dsph_ncoef = 0;
	double dsph_sig0 = 0.0;
	double dsph_sig1 = 0.0;
	bool dsph_ready = false;

	std::vector<double> alpha_cache;
	const std::vector<double>* alpha_x1_ptr = nullptr;
	const std::vector<double>* alpha_x2_ptr = nullptr;
	std::size_t alpha_x1_size = 0;
	double alpha_sig1 = 0.0;
	double alpha_sig2 = 0.0;

	AlignedInnerVector dytemp_flat;

	const double* Dsph_row[MAX_N_FAC + 4 + DG_PREFETCH_ROWS]{};
	double dbr[MAX_N_FAC + 4]{};
};

#endif
