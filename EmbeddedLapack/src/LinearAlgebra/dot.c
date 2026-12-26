/*
 * dot.c
 *
 *  Created on: 15 feb. 2019
 *      Author: Daniel Mårtensson
 */

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include "declareFunctions.h"

/*
 * Find the dot product of two vectors A and B with the same size: row x 1
 * MATLAB code:
 * >> A =    [1,2,3,5,8]
   A =
	   1   2   3   5   8
   >> B =  [-3,4,1,5,10]
   B =
	   -3    4    1    5   10
   >> dot(A, B)
   ans =  113
   >>
 *
 *
 */

double dot(double* A, double* B, int row) {
	if (row <= 0) {
		return 0.0;
	}

	int i = 0;

#if defined(__AVX2__) && defined(__FMA__)
	__m256d acc0 = _mm256_setzero_pd();
	__m256d acc1 = _mm256_setzero_pd();
	__m256d acc2 = _mm256_setzero_pd();
	__m256d acc3 = _mm256_setzero_pd();

	for (; i + 15 < row; i += 16) {
		acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i), _mm256_loadu_pd(B + i), acc0);
		acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i + 4), _mm256_loadu_pd(B + i + 4), acc1);
		acc2 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i + 8), _mm256_loadu_pd(B + i + 8), acc2);
		acc3 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i + 12), _mm256_loadu_pd(B + i + 12), acc3);
	}

	acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));

	for (; i + 3 < row; i += 4) {
		acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i), _mm256_loadu_pd(B + i), acc0);
	}

	__m128d lo = _mm256_castpd256_pd128(acc0);
	__m128d hi = _mm256_extractf128_pd(acc0, 1);
	__m128d sum2 = _mm_add_pd(lo, hi);
	__m128d shuf = _mm_unpackhi_pd(sum2, sum2);
	double sum = _mm_cvtsd_f64(_mm_add_sd(sum2, shuf));

	for (; i < row; ++i) {
		sum += A[i] * B[i];
	}
	return sum;
#else
	double sum0 = 0.0;
	double sum1 = 0.0;
	double sum2 = 0.0;
	double sum3 = 0.0;

	for (; i + 3 < row; i += 4) {
		sum0 += A[i] * B[i];
		sum1 += A[i + 1] * B[i + 1];
		sum2 += A[i + 2] * B[i + 2];
		sum3 += A[i + 3] * B[i + 3];
	}

	double sum = (sum0 + sum1) + (sum2 + sum3);
	for (; i < row; ++i) {
		sum += A[i] * B[i];
	}
	return sum;
#endif
}
