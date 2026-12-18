/*Matrix Multiplication for Square Matrices*/

#include <iostream>
#include <cuda_runtime.h>
using std::cout;
using std::endl;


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

int main(){
    int N = 4;
    size_t size = N * N * sizeof(int);

    //Stored as 1d array even when its 2d because 2d takes more time for data to move from host and device
    int *h_A = new int[N * N];
    int *h_B = new int[N * N];
    int *h_C = new int[N * N];


    for(int i = 0; i < N * N; i++){
        h_A[i] = i;
        h_B[i] = i + 1;
    }

    //Allocate device memory
    int *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    //Copy data from host to device
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    //Set the number of threads per block and the number of blocks per grid
    dim3 threadsPerBlock(2, 2);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x, 
                        (N + threadsPerBlock.y - 1) / threadsPerBlock.y);

    //Launch the kernel
    matrixMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    cudaDeviceSynchronize();

    //copy from device to host
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    //Print the result as a matrix
    
    cout << "Matrix A:" << endl;
    for(int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            std::cout << h_A[r * N + c] << " ";
        }
        cout << endl;
    }

    cout << "Matrix B:" << endl;
    for(int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            std::cout << h_B[r * N + c] << " ";
        }
        cout << endl;
    }

    cout << "Resultant Matrix C:" << endl;
    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            std::cout << h_C[r * N + c] << " ";
        }
        cout << endl;
    }

    //Now clear device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    //Now clear host memory
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

}