#include <iostream> //This is to print results in c++
#include <cstdio>
#include <cuda_runtime.h> //This is for memalloc andn memcpy in cuda
using std::cout;

//Kernel- adding vectors 
__global__ void vecAdd(float *A, float *B, float *C, int veclen) {
    //global index for each thread
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if(i < veclen) {
        C[i] = A[i] + B[i];
    }
}

//Function to check device properties 
void checkDeviceProperties(cudaDeviceProp deviceProp);

int main(){

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    int veclen = 1024 * 100000; //length of vectors

    //Now create the vectors in host memory (CPU) using pointers to allocate memory
    float *h_A = new float[veclen];
    float *h_B = new float[veclen];
    float *h_C = new float[veclen];

    //Initialize and A and B with values
    for (int i = 0; i < veclen; i++){
        h_A[i] = float(i);
        h_B[i] = float(i * 2);
    }

    
    size_t size = veclen * sizeof(float); //size of vectors in bytes for memalloc

    //Now create the vactors in device memory (GPU) by allocating memory with pointers with each ones size from size variable
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);


    //Now copy the vector data from host to device 
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    vecAdd<<<10,256>>>(d_A, d_B, d_C, veclen);

    cudaDeviceSynchronize();

    //Now copy result from devive to host
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    
    //Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);


    //To test print results - first 10 
    for (int i = 0; i < 10; i++){
        //std::cout << h_A[i] << " + " << h_B[i] << " = " << h_C[i] << std::endl;
    }

    //Free host memory
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    return 0;
}