#include <iostream> //This is to print results in c++
#include <cstdio>
#include <chrono>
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
__global__ void vecSub(float *A, float *B, float *D, int veclen) {
    //global index for each thread
    int i = blockDim.x * blockIdx.x + threadIdx.x;


    if(i < veclen) {
        D[i] = A[i] - B[i];
    }
}

//Function to check device properties 
void checkDeviceProperties(cudaDeviceProp deviceProp);

int main(){



    int veclen = 1024 * 100000; //length of vectors

    //Now create the vectors in host memory (CPU) using pointers to allocate memory
    float *h_A = new float[veclen];
    float *h_B = new float[veclen];
    float *h_C = new float[veclen];
    float *h_D = new float[veclen];

    //Initialize and A and B with values
    for (int i = 0; i < veclen; i++){
        h_A[i] = float(i);
        h_B[i] = float(i * 2);
    }

    //cudaMalloc happens on host side so use standard clock in c++ to record time from host side    
    auto startH = std::chrono::steady_clock::now(); //start time for performance measurement
    
    size_t size = veclen * sizeof(float); //size of vectors in bytes for memalloc

    //Now create the vactors in device memory (GPU) by allocating memory with pointers with each ones size from size variable
    float *d_A, *d_B, *d_C, *d_D;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);
    cudaMalloc(&d_D, size);


    
    auto endH = std::chrono::steady_clock::now();

    auto durationH = std::chrono::duration_cast<std::chrono::milliseconds>(endH - startH);

    cout<< "Time (ms) taken for vector memory allocation: " << durationH.count() << " milliseconds" << std::endl;


    //Now copy the vector data from host to device 
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    //This measures only GPU side work so kernel only
    cudaEvent_t startA, endA, startS, endS;
    cudaEventCreate(&startA);
    cudaEventCreate(&endA);
    cudaEventCreate(&startS);
    cudaEventCreate(&endS);

    cudaStream_t streamAdd, streamSub;
    cudaStreamCreate(&streamAdd);
    cudaStreamCreate(&streamSub);

    int numofThreads = 256;
    int numofBlocks = (veclen + numofThreads - 1) / numofThreads;
    
    cudaEventRecord(startA);
    vecAdd<<<numofBlocks,numofThreads, 0, streamAdd>>>(d_A, d_B, d_C, veclen);
    cudaEventRecord(endA);
    cudaEventSynchronize(endA);


    float totalA = 0.0;
    cudaEventElapsedTime(&totalA, startA, endA);


    cudaEventRecord(startS);
    vecSub<<<numofBlocks, numofThreads, 0, streamSub>>>(d_A, d_B, d_D, veclen);
    cudaEventRecord(endS);
    cudaEventSynchronize(endS);

    float totalS = 0.0;

    cudaEventElapsedTime(&totalS, startS, endS);

    printf("Launch time  (in ms) of add kernel: %f and of sub kernel: %f", totalA, totalS);


    cudaEventDestroy(startA);
    cudaEventDestroy(endA);
    cudaEventDestroy(startS);
    cudaEventDestroy(endS);

    cudaStreamDestroy(streamAdd);
    cudaStreamDestroy(streamSub);

    
    //Now copy result from devive to host
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_D, d_D, size, cudaMemcpyDeviceToHost);
    
    //Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_D);


    //To test print results - first 10 
    for (int i = 0; i < 10; i++){
        //std::cout << h_A[i] << " + " << h_B[i] << " = " << h_C[i] << std::endl;
    }

    //Free host memory
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_D;

    return 0;
}

