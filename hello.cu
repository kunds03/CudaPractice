#include <stdio.h>

__global__ void helloFromGPU() {
    printf("Hello from Legion GPU thread %d!\n", threadIdx.x);
}

int main() {
    helloFromGPU<<<1, 5>>>();
    cudaDeviceSynchronize();
    return 0;
}
