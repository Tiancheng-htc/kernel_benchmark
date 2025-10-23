#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>    // 用于时间测量
#include <iomanip>
#include <tuple>     // 用于返回多个值
#include <cstddef>   // 用于 size_t

// --- CUDA 错误检查 ---
#define CHECK_CUDA(ans) { gpuAssert((ans), __FILE__, __LINE__); }

inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        std::cerr << "CUDA Error: " << cudaGetErrorString(code)
                  << " at " << file << ":" << line << std::endl;
        exit(code);
    }
}

// --- Element-wise Add Kernel ---
// C[i] = A[i] + B[i]
__global__ void addKernel(const float* A, const float* B, float* C, long long N) {
    // 使用 long long 来支持超过 2^31 个元素
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}


class ElementwiseBenchmark {
public:
    ElementwiseBenchmark() {
        // 构造函数，这里不需要 cuBLAS handle
    }

    ~ElementwiseBenchmark() {
        // 析构函数
    }

    /**
     * @brief Benchmark element-wise vector addition (C = A + B).
     * @param N 向量中的元素数量
     * @param iterations 迭代次数
     * @return std::tuple<double, double> (avg_time_ms, bandwidth_gb_s)
     */
    std::tuple<double, double> benchmark_add(long long N, int iterations = 1000) {
        // 分配 GPU 内存
        float *A_d, *B_d, *C_d;
        size_t num_bytes = N * sizeof(float);
        
        CHECK_CUDA(cudaMalloc(&A_d, num_bytes));
        CHECK_CUDA(cudaMalloc(&B_d, num_bytes));
        CHECK_CUDA(cudaMalloc(&C_d, num_bytes));

        // 初始化数据
        // 注意：如果 N 非常大，主机上的 std::vector 也可能耗尽内存
        // 这里我们假设 N 在合理范围内
        std::vector<float> hA(N, 1.5f);
        std::vector<float> hB(N, 2.5f);
        CHECK_CUDA(cudaMemcpy(A_d, hA.data(), num_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(B_d, hB.data(), num_bytes, cudaMemcpyHostToDevice));

        // 设置 Kernel 启动参数
        const int blockSize = 256;
        // 注意：gridSize 必须是 int 或 dim3，但计算时要用 long long
        const int gridSize = (int)((N + blockSize - 1) / blockSize);

        // warm-up
        for (int i = 0; i < 10; ++i) {
            addKernel<<<gridSize, blockSize>>>(A_d, B_d, C_d, N);
        }
        CHECK_CUDA(cudaGetLastError()); // 检查 kernel 启动错误
        CHECK_CUDA(cudaDeviceSynchronize());

        // benchmark
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            addKernel<<<gridSize, blockSize>>>(A_d, B_d, C_d, N);
        }
        // 检查最后一个 kernel 的启动错误
        CHECK_CUDA(cudaGetLastError()); 
        // 等待所有 kernel 完成
        CHECK_CUDA(cudaDeviceSynchronize());
        auto end = std::chrono::high_resolution_clock::now();

        double total_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
        double avg_time_ms = total_time_ms / iterations;

        // 计算带宽 (GB/s)
        // (2次读取 + 1次写入) * N个元素 * 4字节/元素
        double total_bytes_moved = 3.0 * N * sizeof(float);
        
        // (Total Bytes / 1e9) / (Avg Time / 1000)
        // = (Total Bytes * 1000) / (Avg Time * 1e9)
        // = (Total Bytes) / (Avg Time * 1e6)
        // 使用 1e-6 转换 (bytes/ms) 为 (GB/s)
        double bandwidth_gb_s = (total_bytes_moved * 1e-6) / avg_time_ms;

        cudaFree(A_d);
        cudaFree(B_d);
        cudaFree(C_d);

        return std::make_tuple(avg_time_ms, bandwidth_gb_s);
    }
};

int main() {
    std::cout << "===== Element-wise Add Benchmark =====" << std::endl;

    ElementwiseBenchmark bench;

    // 使用 long long (LL) 来定义大的元素数量
    // 1M, 4M, 16M, 64M, 128M elements
    std::vector<long long> element_sizes = {
        1024LL * 1024 * 1,
        1024LL * 1024 * 4,
        1024LL * 1024 * 16,
        1024LL * 1024 * 64,
        1024LL * 1024 * 128
    };

    std::cout << "\n--- Vector Add Benchmark (C = A + B) ---" << std::endl;
    std::cout << std::setw(15) << "N (Elements)" 
              << std::setw(18) << "Avg Time (ms)" 
              << std::endl;

    for (auto &N : element_sizes) {
        double avg_time, bandwidth;
        // 迭代次数减少，因为内存操作很快
        std::tie(avg_time, bandwidth) = bench.benchmark_add(N, 500);
        
        std::cout << std::setw(15) << N
                  << std::setw(18) << std::fixed << std::setprecision(4) << avg_time
                  << std::setw(20) << std::fixed << std::setprecision(2) << bandwidth
                  << std::endl;
    }

    return 0;
}