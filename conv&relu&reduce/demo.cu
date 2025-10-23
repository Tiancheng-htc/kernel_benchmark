#include <cuda_runtime.h>
#include <cudnn.h>      // ✅ 关键：Conv2D 需要 cuDNN
#include <cublas_v2.h>  // (从您之前的代码中保留)
#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <tuple>
#include <cstddef>      // 用于 size_t
#include <cmath>        // 用于 fmaxf

// --- 错误检查宏 ---
#define CHECK_CUDA(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        std::cerr << "CUDA Error: " << cudaGetErrorString(code)
                  << " at " << file << ":" << line << std::endl;
        exit(code);
    }
}

// ✅ cuDNN 错误检查宏
#define CHECK_CUDNN(ans) { gpuAssertCudnn((ans), __FILE__, __LINE__); }
inline void gpuAssertCudnn(cudnnStatus_t stat, const char *file, int line) {
    if (stat != CUDNN_STATUS_SUCCESS) {
        std::cerr << "cuDNN Error: " << cudnnGetErrorString(stat)
                  << " at " << file << ":" << line << std::endl;
        exit(stat);
    }
}


// ===================================================================
//                        Custom CUDA Kernels
// ===================================================================

/**
 * @brief Kernel 1: ReLU (C[i] = max(0, A[i]))
 */
__global__ void reluKernel(const float* A, float* B, long long N) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        B[idx] = fmaxf(0.0f, A[idx]);
    }
}

/**
 * @brief Kernel 2: Reduction (Sum) - Stage 1
 * 每个 block 使用 shared memory 归约一部分数据，并将结果写入 g_out
 */
__global__ void reduceKernel_stage1(const float* g_in, float* g_out, long long N) {
    // 动态分配的共享内存
    extern __shared__ float sdata[];
    
    unsigned int tid = threadIdx.x;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;

    // 从全局内存加载到共享内存
    sdata[tid] = (idx < N) ? g_in[idx] : 0.0f;
    __syncthreads();

    // 在共享内存中执行归约
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // block 0 将其结果写入 g_out
    if (tid == 0) {
        g_out[blockIdx.x] = sdata[0];
    }
}

// ===================================================================
//                         Benchmark Class
// ===================================================================

class CudaBenchmark {
private:
    cudnnHandle_t cudnn_handle_;

public:
    CudaBenchmark() {
        // ✅ 初始化 cuDNN
        CHECK_CUDNN(cudnnCreate(&cudnn_handle_));
    }

    ~CudaBenchmark() {
        // ✅ 销毁 cuDNN
        CHECK_CUDNN(cudnnDestroy(cudnn_handle_));
    }

    /**
     * @brief Benchmark: ReLU (Element-wise)
     * @return tuple (avg_time_ms, bandwidth_gb_s)
     */
    std::tuple<double, double> benchmark_relu(long long N, int iterations = 1000) {
        float *A_d, *B_d;
        size_t num_bytes = N * sizeof(float);
        CHECK_CUDA(cudaMalloc(&A_d, num_bytes));
        CHECK_CUDA(cudaMalloc(&B_d, num_bytes));

        std::vector<float> hA(N, 1.0f); // Host data
        CHECK_CUDA(cudaMemcpy(A_d, hA.data(), num_bytes, cudaMemcpyHostToDevice));

        const int blockSize = 256;
        const int gridSize = (int)((N + blockSize - 1) / blockSize);

        // warm-up
        for (int i = 0; i < 10; ++i) {
            reluKernel<<<gridSize, blockSize>>>(A_d, B_d, N);
        }
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        // benchmark
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            reluKernel<<<gridSize, blockSize>>>(A_d, B_d, N);
        }
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        auto end = std::chrono::high_resolution_clock::now();

        double total_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
        double avg_time_ms = total_time_ms / iterations;

        // 带宽计算: 1次读 (A) + 1次写 (B)
        double total_bytes_moved = 2.0 * N * sizeof(float);
        double bandwidth_gb_s = (total_bytes_moved * 1e-6) / avg_time_ms;

        cudaFree(A_d);
        cudaFree(B_d);
        return std::make_tuple(avg_time_ms, bandwidth_gb_s);
    }

    /**
     * @brief Benchmark: Reduction (Sum)
     * @return tuple (avg_time_ms, bandwidth_gb_s)
     */
    std::tuple<double, double> benchmark_reduce(long long N, int iterations = 500) {
        float *d_in, *d_partial_sums, *d_out;
        size_t num_bytes_in = N * sizeof(float);
        CHECK_CUDA(cudaMalloc(&d_in, num_bytes_in));

        const int blockSize = 256; // 必须是 2 的幂
        const int gridSize = (int)((N + blockSize - 1) / blockSize);
        
        size_t num_bytes_partial = gridSize * sizeof(float);
        CHECK_CUDA(cudaMalloc(&d_partial_sums, num_bytes_partial));
        // 最终结果只有一个 float
        CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));

        std::vector<float> h_in(N, 1.0f);
        CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), num_bytes_in, cudaMemcpyHostToDevice));

        size_t shared_mem_bytes = blockSize * sizeof(float);

        // warm-up
        for (int i = 0; i < 10; ++i) {
            // Stage 1: 将 N 个元素归约为 gridSize 个部分和
            reduceKernel_stage1<<<gridSize, blockSize, shared_mem_bytes>>>(d_in, d_partial_sums, N);
            // Stage 2: 将 gridSize 个部分和归约为 1 个最终和
            reduceKernel_stage1<<<1, blockSize, shared_mem_bytes>>>(d_partial_sums, d_out, gridSize);
        }
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        // benchmark
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            reduceKernel_stage1<<<gridSize, blockSize, shared_mem_bytes>>>(d_in, d_partial_sums, N);
            reduceKernel_stage1<<<1, blockSize, shared_mem_bytes>>>(d_partial_sums, d_out, gridSize);
        }
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        auto end = std::chrono::high_resolution_clock::now();
        
        double total_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
        double avg_time_ms = total_time_ms / iterations;

        // 带宽计算: 基于主要开销——读取 N 个元素
        double total_bytes_moved = 1.0 * N * sizeof(float);
        double bandwidth_gb_s = (total_bytes_moved * 1e-6) / avg_time_ms;

        cudaFree(d_in);
        cudaFree(d_partial_sums);
        cudaFree(d_out);
        return std::make_tuple(avg_time_ms, bandwidth_gb_s);
    }


    /**
     * @brief Benchmark: Conv2D (using cuDNN)
     * @return tuple (avg_time_ms, gflops)
     */
    std::tuple<double, double> benchmark_conv2d(
        int n, int c, int h, int w, // Input NCHW
        int k, int f, int s, int p, // Filter K, Size F, Stride S, Pad P
        int iterations = 100) 
    {
        // 1. 创建描述符 (Descriptors)
        cudnnTensorDescriptor_t xDesc, yDesc;
        cudnnFilterDescriptor_t wDesc;
        cudnnConvolutionDescriptor_t convDesc;

        CHECK_CUDNN(cudnnCreateTensorDescriptor(&xDesc));
        CHECK_CUDNN(cudnnCreateTensorDescriptor(&yDesc));
        CHECK_CUDNN(cudnnCreateFilterDescriptor(&wDesc));
        CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&convDesc));

        // 2. 设置描述符
        CHECK_CUDNN(cudnnSetTensor4dDescriptor(xDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, c, h, w));
        CHECK_CUDNN(cudnnSetFilter4dDescriptor(wDesc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, k, c, f, f));
        CHECK_CUDNN(cudnnSetConvolution2dDescriptor(convDesc, p, p, s, s, 1, 1, CUDNN_CONVOLUTION, CUDNN_DATA_FLOAT));

        // 3. 获取输出维度
        int n_out, c_out, h_out, w_out;
        CHECK_CUDNN(cudnnGetConvolution2dForwardOutputDim(convDesc, xDesc, wDesc, &n_out, &c_out, &h_out, &w_out));
        CHECK_CUDNN(cudnnSetTensor4dDescriptor(yDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n_out, c_out, h_out, w_out));

        // 4. 分配 GPU 内存
        float *x_d, *w_d, *y_d;
        CHECK_CUDA(cudaMalloc(&x_d, n * c * h * w * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&w_d, k * c * f * f * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&y_d, n_out * c_out * h_out * w_out * sizeof(float)));

        // (可选) 初始化数据
        std::vector<float> h_x(n * c * h * w, 1.0f);
        std::vector<float> h_w(k * c * f * f, 1.0f);
        CHECK_CUDA(cudaMemcpy(x_d, h_x.data(), n * c * h * w * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(w_d, h_w.data(), k * c * f * f * sizeof(float), cudaMemcpyHostToDevice));


        // ✅ 5. 查找最佳算法 (Algo) - 使用新的 cuDNN 8+ API
        cudnnConvolutionFwdAlgoPerf_t algoPerf;
        int returnedAlgoCount = 0;
        
        // 我们只请求 1 个最快的算法
        CHECK_CUDNN(cudnnFindConvolutionForwardAlgorithm(
            cudnn_handle_, 
            xDesc, wDesc, convDesc, yDesc,
            1, // Request 1 algorithm
            &returnedAlgoCount, // Get back how many were found
            &algoPerf)); // Get the performance struct

        // 从性能结构中提取算法枚举
        cudnnConvolutionFwdAlgo_t algo = algoPerf.algo;


        // 6. 获取并分配工作空间 (Workspace)
        size_t workspace_bytes = 0;
        // ✅ 使用正确的 algo 变量获取工作空间大小
        CHECK_CUDNN(cudnnGetConvolutionForwardWorkspaceSize(cudnn_handle_, xDesc, wDesc, convDesc, yDesc, algo, &workspace_bytes));
        
        void* workspace_d = nullptr;
        if (workspace_bytes > 0) {
            CHECK_CUDA(cudaMalloc(&workspace_d, workspace_bytes));
        }

        const float alpha = 1.0f, beta = 0.0f;

        // 7. Warm-up
        for (int i = 0; i < 10; ++i) {
            CHECK_CUDNN(cudnnConvolutionForward(
                cudnn_handle_, &alpha,
                xDesc, x_d,
                wDesc, w_d,
                convDesc, algo, workspace_d, workspace_bytes,
                &beta, yDesc, y_d));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // 8. Benchmark
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            CHECK_CUDNN(cudnnConvolutionForward(
                cudnn_handle_, &alpha,
                xDesc, x_d,
                wDesc, w_d,
                convDesc, algo, workspace_d, workspace_bytes,
                &beta, yDesc, y_d));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        auto end = std::chrono::high_resolution_clock::now();

        double total_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
        double avg_time_ms = total_time_ms / iterations;

        // 9. 计算 GFLOPS
        // FLOPS = 2 * K * C * F * F * N_out * H_out * W_out
        double gflops = (2.0 * k * c * f * f * n_out * h_out * w_out * 1e-6) / avg_time_ms;

        // 10. 清理
        if (workspace_d) cudaFree(workspace_d);
        cudaFree(x_d);
        cudaFree(w_d);
        cudaFree(y_d);
        CHECK_CUDNN(cudnnDestroyTensorDescriptor(xDesc));
        CHECK_CUDNN(cudnnDestroyTensorDescriptor(yDesc));
        CHECK_CUDNN(cudnnDestroyFilterDescriptor(wDesc));
        CHECK_CUDNN(cudnnDestroyConvolutionDescriptor(convDesc));

        return std::make_tuple(avg_time_ms, gflops);
    }
};


// ===================================================================
//                            Main Function
// ===================================================================

int main() {
    std::cout << "===== CUDA Operator Benchmark =====" << std::endl;

    CudaBenchmark bench;
    
    // --- 1. ReLU Benchmark ---
    std::cout << "\n--- ReLU Benchmark (Element-wise) ---" << std::endl;
    std::cout << std::setw(15) << "N (Elements)" 
              << std::setw(18) << "Avg Time (ms)" 
              << std::setw(20) << "Bandwidth (GB/s)" << std::endl;
    
    // 1M, 4M, 16M, 64M, 128M elements
    std::vector<long long> relu_sizes = {
        1024LL * 1024 * 1,
        1024LL * 1024 * 4,
        1024LL * 1024 * 16,
        1024LL * 1024 * 64,
        1024LL * 1024 * 128
    };

    for (auto &N : relu_sizes) {
        double avg_time, bandwidth;
        std::tie(avg_time, bandwidth) = bench.benchmark_relu(N, 1000);
        std::cout << std::setw(15) << N
                  << std::setw(18) << std::fixed << std::setprecision(4) << avg_time
                  << std::setw(20) << std::fixed << std::setprecision(2) << bandwidth
                  << std::endl;
    }

    // --- 2. Reduction Benchmark ---
    std::cout << "\n--- Reduction (Sum) Benchmark ---" << std::endl;
    std::cout << std::setw(15) << "N (Elements)" 
              << std::setw(18) << "Avg Time (ms)" 
              << std::setw(20) << "Bandwidth (GB/s)" << std::endl;

    // 1M, 4M, 16M, 64M, 128M elements
    std::vector<long long> reduce_sizes = {
        1024LL * 1024 * 1,
        1024LL * 1024 * 4,
        1024LL * 1024 * 16,
        1024LL * 1024 * 64,
        1024LL * 1024 * 128
    };

    for (auto &N : reduce_sizes) {
        double avg_time, bandwidth;
        std::tie(avg_time, bandwidth) = bench.benchmark_reduce(N, 500);
        std::cout << std::setw(15) << N
                  << std::setw(18) << std::fixed << std::setprecision(4) << avg_time
                  << std::setw(20) << std::fixed << std::setprecision(2) << bandwidth
                  << std::endl;
    }

    // --- 3. Conv2D Benchmark (cuDNN) ---
    // (N, C, H, W, K, F, S, P)
    std::vector<std::tuple<int, int, int, int, int, int, int, int>> conv_sizes = {
        // ResNet-50 L1
        std::make_tuple(64, 3, 224, 224, 64, 7, 2, 3),
        // ResNet-50 3x3 block
        std::make_tuple(64, 64, 56, 56, 64, 3, 1, 1),
        // ResNet-50 1x1 bottleneck
        std::make_tuple(64, 64, 56, 56, 256, 1, 1, 0),
        // Deep 3x3 conv
        std::make_tuple(64, 256, 28, 28, 256, 3, 1, 1),
        // Stride 2 conv
        std::make_tuple(64, 128, 28, 28, 256, 3, 2, 1)
    };

    std::cout << "\n--- Conv2D Benchmark (cuDNN Sgemm) ---" << std::endl;
    std::cout << std::setw(5) << "N" 
              << std::setw(5) << "C"
              << std::setw(5) << "H"
              << std::setw(5) << "W"
              << std::setw(5) << "K"
              << std::setw(5) << "F"
              << std::setw(5) << "S"
              << std::setw(5) << "P"
              << std::setw(18) << "Avg Time (ms)" 
              << std::setw(15) << "GFLOPS" << std::endl;
    
    for (auto &cfg : conv_sizes) {
        int n, c, h, w, k, f, s, p;
        std::tie(n, c, h, w, k, f, s, p) = cfg;
        
        double avg_time, gflops;
        std::tie(avg_time, gflops) = bench.benchmark_conv2d(n, c, h, w, k, f, s, p, 100);
        
        std::cout << std::setw(5) << n
                  << std::setw(5) << c
                  << std::setw(5) << h
                  << std::setw(5) << w
                  << std::setw(5) << k
                  << std::setw(5) << f
                  << std::setw(5) << s
                  << std::setw(5) << p
                  << std::setw(18) << std::fixed << std::setprecision(4) << avg_time
                  << std::setw(15) << std::fixed << std::setprecision(2) << gflops
                  << std::endl;
    }

    return 0;
} // ✅ 移除了文件末尾的 "cd" typo