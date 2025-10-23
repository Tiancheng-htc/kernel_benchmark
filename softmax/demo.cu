#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <cudnn.h>
#include <cuda_runtime.h>

// CUDA error check
#define CHECK_CUDA(call)                                                     \
    do {                                                                     \
        cudaError_t status = (call);                                         \
        if (status != cudaSuccess) {                                         \
            std::cerr << "CUDA Error: " << cudaGetErrorString(status)        \
                      << " at line " << __LINE__ << std::endl;               \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

// cuDNN error check
#define CHECK_CUDNN(call)                                                    \
    do {                                                                     \
        cudnnStatus_t status = (call);                                       \
        if (status != CUDNN_STATUS_SUCCESS) {                                \
            std::cerr << "cuDNN Error: " << cudnnGetErrorString(status)      \
                      << " at line " << __LINE__ << std::endl;               \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)


// 运行一次 softmax 并测量平均耗时
double run_benchmark(
    cudnnHandle_t handle,
    cudnnSoftmaxAlgorithm_t algo,
    cudnnSoftmaxMode_t mode,
    int batch, int channels, int height, int width,
    int iterations)
{
    size_t data_size = batch * channels * height * width;

    float *d_input, *d_output;
    CHECK_CUDA(cudaMalloc(&d_input, data_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_output, data_size * sizeof(float)));

    // 初始化输入数据
    std::vector<float> h_data(data_size, 1.0f);
    CHECK_CUDA(cudaMemcpy(d_input, h_data.data(), data_size * sizeof(float), cudaMemcpyHostToDevice));

    // 定义 tensor 描述符
    cudnnTensorDescriptor_t tensorDesc;
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&tensorDesc));
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(
        tensorDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        batch, channels, height, width));

    // warm-up
    const float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < 5; ++i) {
        CHECK_CUDNN(cudnnSoftmaxForward(
            handle, algo, mode,
            &alpha, tensorDesc, d_input,
            &beta, tensorDesc, d_output));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // benchmark loop
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        CHECK_CUDNN(cudnnSoftmaxForward(
            handle, algo, mode,
            &alpha, tensorDesc, d_input,
            &beta, tensorDesc, d_output));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();


    double ms = std::chrono::duration<double, std::milli>(end - start).count() / iterations;

    // 清理
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(tensorDesc));

    return ms;
}


int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudnnHandle_t handle;
    CHECK_CUDNN(cudnnCreate(&handle));

    int batch = 64, channels = 512, height = 1, width = 1;
    int iterations = 100;

    std::vector<std::pair<std::string, cudnnSoftmaxAlgorithm_t>> algos = {
        {"FAST", CUDNN_SOFTMAX_FAST},
        {"ACCURATE", CUDNN_SOFTMAX_ACCURATE}
    };

    std::vector<std::pair<std::string, cudnnSoftmaxMode_t>> modes = {
        {"INSTANCE", CUDNN_SOFTMAX_MODE_INSTANCE},
        {"CHANNEL", CUDNN_SOFTMAX_MODE_CHANNEL}
    };

    std::cout << "Softmax Benchmark (batch=" << batch
              << ", channels=" << channels
              << ", iterations=" << iterations << ")\n";

    for (const auto& algo_pair : algos) {
        for (const auto& mode_pair : modes) {
            double avg_time = run_benchmark(
                handle, algo_pair.second, mode_pair.second,
                batch, channels, height, width, iterations);

            std::cout << "Algorithm: " << algo_pair.first
                      << ", Mode: " << mode_pair.first
                      << ", Avg time: " << avg_time << " ms\n";
        }
    }

    CHECK_CUDNN(cudnnDestroy(handle));
    return 0;
}
