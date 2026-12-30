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


__global__ void matrixAdd(int* input1, int* input2, int* result, int N, int M){
    int rowidx = blockIdx.y * blockDim.y + threadIdx.y;
    int colidx = blockIdx.x * blockDim.x + threadIdx.x;

    if (rowidx < N && colidx < M){
        for(int i = 0; i < N; i++){
            result[rowidx * N + i] = input1[rowidx * N + i] + input2[rowidx * N + i];
        }
    }

}

int main(){
    int M = 2;
    int N = 3;
    int size = M * N * sizeof(int);

    int *h_A = new int[M * N];
    int *h_A1 = new int[M * N];
    int *h_B = new int[N * M];
    int *h_B1 = new int [N * M];

    //Final resulting matrix
    int *h_C = new int[N * M];


    for(int i = 0; i < M *N; i++){
        h_A[i] = i;
    }

    for(int i = 0; i < M *N; i++){
        h_A1[i] = i + 1;
    }

    //Allocate device memory (GPU)
    int *d_A, *d_B;
    int *d_A1, *d_B1;
    int *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_A1, size);
    cudaMalloc(&d_B1, size);
    cudaMalloc(&d_C, size);


    //Copy data from host to device
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_A1, h_A1, size, cudaMemcpyHostToDevice);

    //Streams- both transpose happen concurrently while Add stream waits for the transpose kernels to finish
    cudaStream_t streamTA, streamTA1, streamAdd;

    //Event markers to check if streams are done
    cudaEvent_t transposeDoneA, transposeDoneA1;

    cudaStreamCreate(&streamTA);
    cudaStreamCreate(&streamTA1);
    cudaStreamCreate(&streamAdd);

    cudaEventCreate(&transposeDoneA);
    cudaEventCreate(&transposeDoneA1);


    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x, (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    //Transpose of input 1 matrix 
    transpose<<<blocksPerGrid, threadsPerBlock, 0, streamTA>>>(d_A, d_B, M, N);
    cudaEventRecord(transposeDoneA, streamTA);

    //Transpose of input 2 matrix
    transpose<<<blocksPerGrid, threadsPerBlock,0, streamTA1>>>(d_A1, d_B1, M, N);
    cudaEventRecord(transposeDoneA1, streamTA1);

    //Waits for BOTH events 
    cudaStreamWaitEvent(streamAdd, transposeDoneA, 0);
    cudaStreamWaitEvent(streamAdd, transposeDoneA1, 0);


    //Add the two input matrix and result is in C
    matrixAdd<<<blocksPerGrid, threadsPerBlock, 0, streamAdd>>>(d_B, d_B1, d_C, N, M);





    cudaDeviceSynchronize();


    cudaMemcpy(h_B, d_B, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_B1, d_B1, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);



    //Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_A1);
    cudaFree(d_B1);
    cudaFree(d_A);
    cudaFree(d_C);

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

    std::cout << "Original Matrix A1:" << std::endl;
    for(int i = 0; i < M; i++){
        for(int j = 0; j < N; j++){
            std::cout << h_A1[i * N + j] << " ";
        }
        std::cout << std::endl;
    }
    
    std::cout << "Transposed Matrix B1:" << std::endl;
    for(int i = 0; i < N; i++){
        for(int j = 0; j < M; j++){
            std::cout << h_B1[i * M + j] << " ";
        }
        std::cout << std::endl;
    }

    std::cout << "Added matrix C:" << std::endl;
    for(int i = 0; i < N; i++){
        for(int j = 0; j < M; j++){
            std::cout << h_C[i * M + j] << " ";
        }
        std::cout << std::endl;
    }

    //Free host memory
    delete[] h_A;
    delete[] h_B;
    delete[] h_A1;
    delete[] h_B1;
    delete[] h_C;
}



