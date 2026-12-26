/*
 * mul.c
 *
 *  Created on: 10 feb. 2019
 *      Author: Daniel Mårtensson
 */
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include "declareFunctions.h"

static void mul_row_scale(double* restrict c_row, const double* restrict b_row, double a_ik, int column_b) {
	int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
	const __m256d va = _mm256_set1_pd(a_ik);
	for (; j + 15 < column_b; j += 16) {
		_mm256_storeu_pd(c_row + j, _mm256_mul_pd(va, _mm256_loadu_pd(b_row + j)));
		_mm256_storeu_pd(c_row + j + 4, _mm256_mul_pd(va, _mm256_loadu_pd(b_row + j + 4)));
		_mm256_storeu_pd(c_row + j + 8, _mm256_mul_pd(va, _mm256_loadu_pd(b_row + j + 8)));
		_mm256_storeu_pd(c_row + j + 12, _mm256_mul_pd(va, _mm256_loadu_pd(b_row + j + 12)));
	}
	for (; j + 3 < column_b; j += 4) {
		_mm256_storeu_pd(c_row + j, _mm256_mul_pd(va, _mm256_loadu_pd(b_row + j)));
	}
#else
	for (; j + 3 < column_b; j += 4) {
		c_row[j] = a_ik * b_row[j];
		c_row[j + 1] = a_ik * b_row[j + 1];
		c_row[j + 2] = a_ik * b_row[j + 2];
		c_row[j + 3] = a_ik * b_row[j + 3];
	}
#endif
	for (; j < column_b; j++) {
		c_row[j] = a_ik * b_row[j];
	}
}

static void mul_row_axpy(double* restrict c_row, const double* restrict b_row, double a_ik, int column_b) {
	int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
	const __m256d va = _mm256_set1_pd(a_ik);
	for (; j + 15 < column_b; j += 16) {
		_mm256_storeu_pd(c_row + j, _mm256_fmadd_pd(va, _mm256_loadu_pd(b_row + j), _mm256_loadu_pd(c_row + j)));
		_mm256_storeu_pd(c_row + j + 4, _mm256_fmadd_pd(va, _mm256_loadu_pd(b_row + j + 4), _mm256_loadu_pd(c_row + j + 4)));
		_mm256_storeu_pd(c_row + j + 8, _mm256_fmadd_pd(va, _mm256_loadu_pd(b_row + j + 8), _mm256_loadu_pd(c_row + j + 8)));
		_mm256_storeu_pd(c_row + j + 12, _mm256_fmadd_pd(va, _mm256_loadu_pd(b_row + j + 12), _mm256_loadu_pd(c_row + j + 12)));
	}
	for (; j + 3 < column_b; j += 4) {
		_mm256_storeu_pd(c_row + j, _mm256_fmadd_pd(va, _mm256_loadu_pd(b_row + j), _mm256_loadu_pd(c_row + j)));
	}
#else
	for (; j + 3 < column_b; j += 4) {
		c_row[j] += a_ik * b_row[j];
		c_row[j + 1] += a_ik * b_row[j + 1];
		c_row[j + 2] += a_ik * b_row[j + 2];
		c_row[j + 3] += a_ik * b_row[j + 3];
	}
#endif
	for (; j < column_b; j++) {
		c_row[j] += a_ik * b_row[j];
	}
}

/*
 * Multiply A with size row_a x column_a with matrix B with size column_a x column_b and get matrix C with row_a x column_b
 */

void mul(double* A, double* B, bool elementWise, double* C, int row_a, int column_a, int column_b) {

	/*
	 * C = A*B if elementWise = false
	 * C = A.*B if elementWise = true
	 */

	// Data matrix
	double* data_a = A;
	double* data_b = B;
	//double* C = C; // No need

	if (elementWise == true) {

		// Dot multiply all values
		if (column_b > 1) { // If matrix b is a matrix
			const size_t total = (row_a > 0 && column_a > 0) ? (size_t)row_a * (size_t)column_a : 0;
			for (size_t idx = 0; idx < total; idx++) {
				// Do element wise mutiplication. In MATLAB it is A.*A
				C[idx] = A[idx] * B[idx];
			}
		} else {
			// If matrix b is a vector
			for (int i = 0; i < row_a; i++) {
				const double b_val = B[i];
				const double* a_row = A + (size_t)i * (size_t)column_a;
				double* c_row = C + (size_t)i * (size_t)column_a;
				for (int j = 0; j < column_a; j++) {
					// Do element wise mutiplication. In MATLAB it is A.*b
					c_row[j] = a_row[j] * b_val;
				}
			}
		}

	} else {
		if (row_a <= 0 || column_b <= 0) {
			return;
		}
		if (column_a <= 0) {
			memset(C, 0, (size_t)row_a * (size_t)column_b * sizeof(double));
			return;
		}

		const size_t size_a = (size_t)row_a * (size_t)column_a;
		const size_t size_b = (size_t)column_a * (size_t)column_b;
		const size_t size_c = (size_t)row_a * (size_t)column_b;
		const uintptr_t a_lo = (uintptr_t)A;
		const uintptr_t a_hi = (uintptr_t)(A + size_a);
		const uintptr_t b_lo = (uintptr_t)B;
		const uintptr_t b_hi = (uintptr_t)(B + size_b);
		const uintptr_t c_lo = (uintptr_t)C;
		const uintptr_t c_hi = (uintptr_t)(C + size_c);
		const bool disjoint = (c_hi <= a_lo || a_hi <= c_lo) && (c_hi <= b_lo || b_hi <= c_lo);

		if (disjoint) {
			if (column_b == 1) {
				for (int i = 0; i < row_a; i++) {
					C[i] = dot(A + (size_t)i * (size_t)column_a, B, column_a);
				}
			} else {
				for (int i = 0; i < row_a; i++) {
					const double* a_row = A + (size_t)i * (size_t)column_a;
					double* c_row = C + (size_t)i * (size_t)column_b;
					mul_row_scale(c_row, B, a_row[0], column_b);
					for (int k = 1; k < column_a; k++) {
						mul_row_axpy(c_row, B + (size_t)k * (size_t)column_b, a_row[k], column_b);
					}
				}
			}
		} else {
			// Fallback when output aliases an input buffer
			for (int i = 0; i < row_a; i++) {
				for (int j = 0; j < column_b; j++) {
					data_a = &A[(size_t)i * (size_t)column_a];
					data_b = &B[j];
					double sum = 0.0;
					for (int k = 0; k < column_a; k++) {
						sum += *data_a * *data_b;
						data_a++;
						data_b += column_b;
					}
					*C++ = sum;
				}
			}
		}
	}
}
