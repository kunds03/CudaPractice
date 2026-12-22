#include <iostream>
#include <cuda_runtime.h>
#include "error_util.cuh"
using std::cout;
using std::endl;

//Kernel will multiple a vector by a scalar value
__global__ void mulScalar(int* A, int *B, int scalar, int N){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N){
        B[idx] = A[idx] * scalar;
    }
}

int main(){
    int N = 1 << 20; //Bitwise left shift operator; 1 << 20 means 1 * 2^20 = 1048576
    size_t size  = N * sizeof(int);

    int scalar = 2;

    int *h_A = new int[N];
    int *h_B = new int[N];

    //Initialize vector on host
    for (int i = 0; i < N; i++){
        h_A[i] = i;
    }

    //Allocate device memory
    int *d_A, *d_B;
    check(cudaMalloc(&d_A, size), "CudaMalloc d_A");
    check(cudaMalloc(&d_B, size), "CudaMalloc d_B");

    check(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice), "CudaMemcpy d_A");

    const int threadsPerBlock = 256;
    const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    mulScalar<<<blocksPerGrid, threadsPerBlock>>> (d_A, d_B, scalar, N);
    check_kernel("Kernel mulScalar");
    cudaMemcpy(h_B, d_B, size, cudaMemcpyDeviceToHost);

    //Free device memory
    cudaFree(d_A);
    cudaFree(d_B);

    //Print results
    /*for(int i = 0; i < N; i++){
        cout << h_B[i] << endl;
    }*/

    //Free host memory
    delete[] h_A;
    delete[] h_B;

}