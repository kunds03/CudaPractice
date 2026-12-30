#pragma once
#include <cuda_runtime.h>

void launchTranspose(const int* d_A, int* d_B, int M, int N, cudaStream_t stream = 0);
void launchMatMul(const int* d_A, const int* d_B, int* d_C, int M, int N, int K, cudaStream_t stream = 0);
void launchSquareMatrixMul(const int* d_A, const int* d_B, int* d_C, int N, cudaStream_t stream = 0);
void launchMatrixAdd(const int* d_input1, const int* d_input2, int* d_result, int N, int M, cudaStream_t stream = 0);
