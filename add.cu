#include <iostream> //This is to print results in c++
#include <cstdio>
#include <chrono>
#include <cuda_runtime.h> //This is for memalloc andn memcpy in cuda
using std::cout;

//Kernel- adding vectors 
__global__ void vecAdd(float *A, float *B, float *C, int veclen) {
    //global index for each thread
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    //printf("BlockDim:%d BlockIdx:%d ThreadIdx:%d GlobalIndex:%d\n", blockDim.x, blockIdx.x, threadIdx.x, i);
    //cout << "BlockDim:" << blockDim.x << " BlockIdx:" << blockIdx.x << " ThreadIdx:" << threadIdx.x << " GlobalIndex:" << i << std::endl;

    if(i < veclen) {
        C[i] = A[i] + B[i];
    }
}

int main(){
    
    cudaDeviceProp deviceProp;
    cudaError_t err = cudaGetDeviceProperties(&deviceProp, 0);
    if (err == cudaSuccess){
        cout << "Device Name: " << deviceProp.name << std::endl;
        cout << "Total Global Memory: " << deviceProp.totalGlobalMem << std::endl;
        cout << "Shared Memory per Block: " << deviceProp.sharedMemPerBlock << std::endl;
        cout << "Registers per Block: " << deviceProp.regsPerBlock << std::endl;
        cout << "Warp Size: " << deviceProp.warpSize << std::endl;
        cout << "Max Threads per Block: " << deviceProp.maxThreadsPerBlock << std::endl;
        cout << "Max Threads Dim: " << deviceProp.maxThreadsDim[0] << ", " << deviceProp.maxThreadsDim[1] << ", " << deviceProp.maxThreadsDim[2] << std::endl;
        cout << "Max Grid Size: " << deviceProp.maxGridSize[0] << ", " << deviceProp.maxGridSize[1] << ", " << deviceProp.maxGridSize[2] << std::endl;
        cout << "Total Constant Memory: " << deviceProp.totalConstMem << std::endl;
        cout << "Major Compute Capability: " << deviceProp.major << std::endl;
        cout << "Minor Compute Capability: " << deviceProp.minor << std::endl;
        cout << "Multi Processor Count: " << deviceProp.multiProcessorCount << std::endl;
        cout << "Integrated: " << deviceProp.integrated << std::endl;
        cout << "Can Map Host Memory: " << deviceProp.canMapHostMemory << std::endl;
        cout << "Max Texture 1D: " << deviceProp.maxTexture1D << std::endl;
        cout << "Max Texture 2D: " << deviceProp.maxTexture2D[0] << ", " << deviceProp.maxTexture2D[1] << std::endl;
        cout << "Max Texture 3D: " << deviceProp.maxTexture3D[0] << ", " << deviceProp.maxTexture3D[1] << ", " << deviceProp.maxTexture3D[2] << std::endl;
        cout << "Max Texture Cubemap: " << deviceProp.maxTextureCubemap << std::endl;
        cout << "Max Texture 1D Layered: " << deviceProp.maxTexture1DLayered[0] << ", " << deviceProp.maxTexture1DLayered[1] << std::endl;

    }
    cout << "Device Name: " << deviceProp.name << std::endl; 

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

    
    auto start = std::chrono::steady_clock::now(); //start time for performance measurement
    
    size_t size = veclen * sizeof(float); //size of vectors in bytes for memalloc
    //Now create the vactors in device memory (GPU) by allocating memory with pointers with each ones size from size variable
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);


    
    auto end = std::chrono::steady_clock::now();

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    //cout<< "Time taken for vector memory allocation: " << duration.count() << " milliseconds" << std::endl;


    //Now copy the vector data from host to device 
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);


    end = std::chrono::steady_clock::now();

    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    //cout << "Time taken for vector after copy: " << duration.count() << " milliseconds" << std::endl;
    //Now call the kernel and pass the device pointers and veclen
    //4 blocks of 256 threads each -> 4 *256 = 1024 (why 256? because gpu uses warps of 32 threads so 256 is a multiple of 32!!!)

    vecAdd<<<10,256>>>(d_A, d_B, d_C, veclen);

    //Wait for all threads to finish before copying back to host by using synchroize
    end = std::chrono::steady_clock::now();

    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    //cout << "Time taken for vector before synchronize: " << duration.count() << " milliseconds" << std::endl;
    cudaDeviceSynchronize();

    end = std::chrono::steady_clock::now();

    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    //cout << "Time taken for after sync: " << duration.count() << " milliseconds" << std::endl;

    //Now copy result from devive to host
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);


    end = std::chrono::steady_clock::now();

    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    //cout << "Time taken for c array copy: " << duration.count() << " milliseconds" << std::endl;

    //To test print results - first 10 
    for (int i = 0; i < 10; i++){
        //std::cout << h_A[i] << " + " << h_B[i] << " = " << h_C[i] << std::endl;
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