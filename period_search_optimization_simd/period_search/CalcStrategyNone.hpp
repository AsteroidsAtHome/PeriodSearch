// ReSharper disable CppInconsistentNaming
#pragma once

#include "CalcStrategy.hpp"
#include "constants.h"
#include "arrayHelpers.hpp"

#ifndef CSNO
#define CSNO

class CalcStrategyNone final : public CalcStrategy
{
public:
#if defined _WIN32
#pragma warning(disable:26495)
#endif

	CalcStrategyNone() = default;

    void mrqcof(std::vector<std::vector<double>>& x1, std::vector<std::vector<double>>& x2, std::vector<double>& x3, std::vector<double>& y,
		std::vector<double>& sig, std::vector<double>& a, std::vector<int>& ia, int ma,
		std::vector<double>& beta, int mfit, int lastone, int lastma, double& trial_chisq, globals& gl, const bool isCovar) override;

	void bright(double t, std::vector<double>& cg, int ncoef, globals &gl) override;

	void conv(int nc, int ma, globals &gl) override;

	void curv(std::vector<double>& cg, globals &gl) override;

	void gauss_errc(struct globals& gl, const int n, std::vector<double>& b, int &error) override;

private:
	double php[N_PHOT_PAR + 1];
	double dphp[N_PHOT_PAR + 1];
	double e[4];
	double e0[4];
	double de[4][4];
	double de0[4][4];
	double tmat[4][4];
	double dtm[4][4][4];

	double cos_alpha;
	// double alpha;
	double cl;
	double cls;
	double dnom;
	double s;

	double tmpdyda1;
	double tmpdyda2;
	double tmpdyda3;
	double tmpdyda4;
	double tmpdyda5;

	int ncoef0;
};

#endif