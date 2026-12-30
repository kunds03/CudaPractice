#include <iostream>
#include <cuda_runtime.h>
#include <cstdio>

using std::cout;
using std::endl;


__global__ void matMul(int *A, int *B, int *C, int M, int N, int K){
    int rowidx = blockIdx.y * blockDim.y + threadIdx.y;
    int colidx = blockIdx.x * blockDim.x + threadIdx.x;

    //Check if the thread is within the bounds of the output matrix C
    if(rowidx < M && colidx < K){
        int sum = 0;
        for(int i = 0; i < N; i++){
            printf("A: row:%d N:* %d + i:%d = %d, B: i:%d K:* %d + col:%d = %dd\n", rowidx, N, i, rowidx * N + i,i, K, colidx, i * K + colidx);
            sum += A[rowidx * N + i] * B[i * K + colidx];
        }
        C[rowidx * K + colidx] = sum;
    }

}

int main(){

    int M = 4;
    int N = 3;
    int K = 2;


    //Allocate matrices: A = M x N; Matrix B = N x K; Matrix C = M x K
    int *h_A = new int[M *N];
    int *h_B = new int[N * K];
    int *h_C = new int[M * K];

    //Initialize matrices A and B with some values
    for(int i = 0; i < M * N; i++){
        h_A[i] = i;
    }

    for(int i = 0; i < N * K; i++){
        h_B[i] = i + 1;
    }

    //Calculate the size of matrices
    size_t sizeA = M * N * sizeof(int);
    size_t sizeB = N * K * sizeof(int);
    size_t sizeC = M * K * sizeof(int);


    //Allocate device memory (GPU)
    int *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, sizeA);
    cudaMalloc(&d_B, sizeB);
    cudaMalloc(&d_C, sizeC);


    //Copy matrices A and B from host to device
    cudaMemcpy(d_A, h_A, sizeA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeB, cudaMemcpyHostToDevice);

    //Launch kernel to perform matrix multiplication
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((K + threadsPerBlock.x - 1) / threadsPerBlock.x, (M + threadsPerBlock.y - 1) / threadsPerBlock.y);
    matMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, M, N, K);


    //Copy result matrix C from device to host
    cudaMemcpy(h_C, d_C, sizeC, cudaMemcpyDeviceToHost);

    //Print matrices A and B

    cout << "Matrix A:" << endl;
    for(int i = 0; i < M; i++){
        for(int j = 0; j < N; j++){
            cout << h_A[i * N + j] << " ";
        }
        cout << endl;
    }

    cout << "Matrix B:" << endl;
    for(int i = 0; i < N; i++){
        for(int j = 0; j < K; j++){
            cout << h_B[i * K + j] << " ";
        }
        cout << endl;
    }
    
    //Print result matrix C
    cout << "Result matrix C:" << endl;
    for(int i = 0; i < M; i++){
        for(int j = 0; j < K; j++){
            cout << h_C[i * K + j] << " ";
        }
        cout << endl;
    }
  

    //Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    //Free host memory
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    return 0;
}