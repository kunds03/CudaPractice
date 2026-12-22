#include <cuda_runtime.h>
#include <iostream>



__global__ void transpose(int *A, int *B, int M, int N){
    int rowidx = blockIdx.y * blockDim.y + threadIdx.y;
    int colidx = blockIdx.x * blockDim.x + threadIdx.x;

    if(rowidx < M && colidx < N){
        for (int i = 0; i < N; i++){
            B[i * M + rowidx] = A[rowidx * N + i];
        }
    }
}



int main(){
    int M = 2;
    int N = 3;
    int size = M * N * sizeof(int);

    int *h_A = new int[M * N];
    int *h_B = new int[N * M];

    for(int i = 0; i < M *N; i++){
        h_A[i] = i;
    }

    //Allocate device memory (GPU)
    int *d_A, *d_B;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);

    //Copy data from host to device
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x, (M + threadsPerBlock.y - 1) / threadsPerBlock.y);
    transpose<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, M, N);

    cudaDeviceSynchronize();

    cudaMemcpy(h_B, d_B, size, cudaMemcpyDeviceToHost);

    //Free device memory
    cudaFree(d_A);
    cudaFree(d_B);

    std::cout << "Original Matrix A:" << std::endl;
    for(int i = 0; i < M; i++){
        for(int j = 0; j < N; j++){
            std::cout << h_A[i * N + j] << " ";
        }
        std::cout << std::endl;
    }
    
    std::cout << "Transposed Matrix B:" << std::endl;
    for(int i = 0; i < N; i++){
        for(int j = 0; j < M; j++){
            std::cout << h_B[i * M + j] << " ";
        }
        std::cout << std::endl;
    }

    //Free host memory
    delete[] h_A;
    delete[] h_B;
}
