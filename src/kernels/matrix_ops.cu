#include "matrix_ops.cuh"
#include "error_util.cuh"
//Matrix Transpose  Kernel
__global__ void transpose(int *A, int *B, int M, int N){
    int rowidx = blockIdx.y * blockDim.y + threadIdx.y;
    int colidx = blockIdx.x * blockDim.x + threadIdx.x;

    if(rowidx < M && colidx < N){
        for (int i = 0; i < N; i++){
            B[i * M + rowidx] = A[rowidx * N + i];
        }
    }
}


//Matrix Multiplication kernel
__global__ void matMul(int *A, int *B, int *C, int M, int N, int K){
    int rowidx = blockIdx.y * blockDim.y + threadIdx.y;
    int colidx = blockIdx.x * blockDim.x + threadIdx.x;

    //Check if the thread is within the bounds of the output matrix C
    if(rowidx < M && colidx < K){
        int sum = 0;
        for(int i = 0; i < N; i++){
            sum += A[rowidx * N + i] * B[i * K + colidx];
        }
        C[rowidx * K + colidx] = sum;
    }

}

//Square Matrix Multiplication Practice kernel
__global__ void matrixMul(int *A, int *B, int *C, int N){
    int rowidx = blockIdx.y * blockDim.y + threadIdx.y;
    int colidx = blockIdx.x * blockDim.x + threadIdx.x;
     
    if(rowidx < N && colidx < N){
        int sum = 0;
        for(int i = 0; i < N; i++){
            sum += A[rowidx * N + i] * B[i * N + colidx];
        }
        C[rowidx * N + colidx] = sum;  
    }
}


//Matrix Addition kernel
__global__ void matrixAdd(int* input1, int* input2, int* result, int N, int M){
    int rowidx = blockIdx.y * blockDim.y + threadIdx.y;
    int colidx = blockIdx.x * blockDim.x + threadIdx.x;

    if (rowidx < N && colidx < M){
        for(int i = 0; i < N; i++){
            result[rowidx * N + i] = input1[rowidx * N + i] + input2[rowidx * N + i];
        }
    }

}

//Launch Functions 
void launchTranspose(const int* d_A, int* d_B, int M, int N, cudaStream_t stream) {
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    transpose<<<blocks, threads, 0, stream>>>(const_cast<int*>(d_A), d_B, M, N);
    check(cudaGetLastError(), "transpose launch");
}

void launchMatMul(const int* d_A, const int* d_B, int* d_C, int M, int N, int K, cudaStream_t stream) {
    dim3 threads(16, 16);
    dim3 blocks((K + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    matMul<<<blocks, threads, 0, stream>>>(const_cast<int*>(d_A), const_cast<int*>(d_B), d_C, M, N, K);
    check(cudaGetLastError(), "matMul launch");
}

void launchSquareMatrixMul(const int* d_A, const int* d_B, int* d_C, int N, cudaStream_t stream) {
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);
    matrixMul<<<blocks, threads, 0, stream>>>(const_cast<int*>(d_A), const_cast<int*>(d_B), d_C, N);
    check(cudaGetLastError(), "squareMatrixMul launch");
}

void launchMatrixAdd(const int* d_input1, const int* d_input2, int* d_result, int N, int M, cudaStream_t stream) {
    dim3 threads(16, 16);
    dim3 blocks((M + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);
    matrixAdd<<<blocks, threads, 0, stream>>>(const_cast<int*>(d_input1), const_cast<int*>(d_input2), d_result, N, M);
    check(cudaGetLastError(), "matrixAdd launch");
}