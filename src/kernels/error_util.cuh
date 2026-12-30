#pragma once

#include <iostream>
#include <cstdlib>
#include <cuda_runtime.h>

inline void check(cudaError_t err, const char* operation = "default") {
    if (err != cudaSuccess) {
        std::cerr << "Error while executing. Reason: " << cudaGetErrorString(err) 
                  << " during operation: " << operation << std::endl;
        std::exit(EXIT_FAILURE);
    }
    /*else {
        std::cout << "Operation: " << operation << " executed successfully." << std::endl;
    }*/
}

inline void check_kernel(const char* operation = "kernel") {
    check(cudaGetLastError(), operation);
    check(cudaDeviceSynchronize(), operation);
}
