#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>    // ✅ 已经包含了时间测量
#include <iomanip>
#include <tuple>     // ✅ 关键：tuple/tie 需要这个头文件

#define CHECK_CUDA(ans) { gpuAssert((ans), __FILE__, __LINE__); }
#define CHECK_CUBLAS(ans) { gpuAssertCublas((ans), __FILE__, __LINE__); }

inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        std::cerr << "CUDA Error: " << cudaGetErrorString(code)
                  << " at " << file << ":" << line << std::endl;
        exit(code);
    }
}

inline void gpuAssertCublas(cublasStatus_t stat, const char *file, int line) {
    if (stat != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "cuBLAS Error " << stat << " at " << file << ":" << line << std::endl;
        exit(stat);
    }
}

class CublasBenchmark {
private:
    cublasHandle_t handle_;

public:
    CublasBenchmark() {
        CHECK_CUBLAS(cublasCreate(&handle_));
        CHECK_CUBLAS(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST));
    }

    ~CublasBenchmark() {
        cublasDestroy(handle_);
    }

    // ✅ 返回一个 tuple (avg_time_ms, gflops)
    std::tuple<double, double> benchmark_gemm(int m, int n, int k, int iterations = 1000) {
        // ... (分配和初始化代码不变) ...
        float *A, *B, *C;
        CHECK_CUDA(cudaMalloc(&A, m * k * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&B, k * n * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&C, m * n * sizeof(float)));
        std::vector<float> hA(m * k, 1.0f), hB(k * n, 1.0f);
        CHECK_CUDA(cudaMemcpy(A, hA.data(), m * k * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(B, hB.data(), k * n * sizeof(float), cudaMemcpyHostToDevice));
        const float alpha = 1.0f, beta = 0.0f;

        // warm-up
        for (int i = 0; i < 10; ++i) {
            CHECK_CUBLAS(cublasSgemm(
                handle_, CUBLAS_OP_N, CUBLAS_OP_N,
                m, n, k,
                &alpha,
                A, m,
                B, k,
                &beta,
                C, m));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // ✅ benchmark (这部分已经是时间测量了)
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            CHECK_CUBLAS(cublasSgemm(
                handle_, CUBLAS_OP_N, CUBLAS_OP_N,
                m, n, k,
                &alpha,
                A, m,
                B, k,
                &beta,
                C, m));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        auto end = std::chrono::high_resolution_clock::now();

        // ✅ 计算平均时间（毫秒）
        double total_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
        double avg_time_ms = total_time_ms / iterations;

        // 计算GFLOPS
        double gflops = (2.0 * m * n * k * 1e-6) / avg_time_ms;

        cudaFree(A);
        cudaFree(B);
        cudaFree(C);

        // ✅ 返回两个值
        return std::make_tuple(avg_time_ms, gflops);
    }

    // ✅ 返回一个 tuple (avg_time_ms, gflops)
    std::tuple<double, double> benchmark_gemv(int m, int n, int iterations = 1000) {
        // ... (分配和初始化代码不变) ...
        float *A, *x, *y;
        CHECK_CUDA(cudaMalloc(&A, m * n * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&x, n * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&y, m * sizeof(float)));
        std::vector<float> hA(m * n, 1.0f), hx(n, 1.0f);
        CHECK_CUDA(cudaMemcpy(A, hA.data(), m * n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        const float alpha = 1.0f, beta = 0.0f;

        // warm-up
        for (int i = 0; i < 10; ++i) {
            CHECK_CUBLAS(cublasSgemv(
                handle_, CUBLAS_OP_N,
                m, n,
                &alpha, A, m,
                x, 1,
                &beta, y, 1));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // ✅ benchmark (这部分已经是时间测量了)
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            CHECK_CUBLAS(cublasSgemv(
                handle_, CUBLAS_OP_N,
                m, n,
                &alpha, A, m,
                x, 1,
                &beta, y, 1));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        auto end = std::chrono::high_resolution_clock::now();

        // ✅ 计算平均时间（毫秒）
        double total_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
        double avg_time_ms = total_time_ms / iterations;

        // 计算 GFLOPS
        double gflops = (2.0 * m * n * 1e-6) / avg_time_ms;

        cudaFree(A);
        cudaFree(x);
        cudaFree(y);

        // ✅ 返回两个值
        return std::make_tuple(avg_time_ms, gflops);
    }
};

int main() {
    std::cout << "===== cuBLAS GEMM + GEMV Benchmark =====" << std::endl;

    CublasBenchmark bench;

    std::vector<std::tuple<int, int, int>> gemm_sizes = {
        std::make_tuple(512, 512, 512),
        std::make_tuple(1024, 1024, 1024),
        std::make_tuple(2048, 2048, 2048),
        std::make_tuple(4096, 4096, 4096)
    };

    std::cout << "\n--- GEMM Benchmark (Sgemm) ---" << std::endl;
    // ✅ 更新表头
    std::cout << std::setw(10) << "M" 
              << std::setw(10) << "N" 
              << std::setw(10) << "K" 
              << std::setw(15) << "Avg Time (ms)"
              << std::setw(15) << "GFLOPS" << std::endl;

    for (auto &cfg : gemm_sizes) {
        int m, n, k;
        std::tie(m, n, k) = cfg;
        
        // ✅ 使用 std::tie 接收两个返回值
        double avg_time, gflops;
        std::tie(avg_time, gflops) = bench.benchmark_gemm(m, n, k, 200);
        
        // ✅ 更新输出
        std::cout << std::setw(10) << m
                  << std::setw(10) << n
                  << std::setw(10) << k
                  << std::setw(15) << std::fixed << std::setprecision(4) << avg_time
                  << std::setw(15) << std::fixed << std::setprecision(2) << gflops
                  << std::endl;
    }

    std::vector<std::pair<int, int>> gemv_sizes = {
        {1024, 1024},
        {4096, 4096},
        {8192, 8192},
        {16384, 16384}
    };

    std::cout << "\n--- GEMV Benchmark (Sgemv) ---" << std::endl;
    // ✅ 更新表头
    std::cout << std::setw(10) << "M"
              << std::setw(10) << "N"
              << std::setw(15) << "Avg Time (ms)"
              << std::setw(15) << "GFLOPS" << std::endl;

    for (auto &cfg : gemv_sizes) {
        int m = cfg.first, n = cfg.second;
        
        // ✅ 使用 std::tie 接收两个返回值
        double avg_time, gflops;
        std::tie(avg_time, gflops) = bench.benchmark_gemv(m, n, 1000);

        // ✅ 更新输出
        std::cout << std::setw(10) << m
                  << std::setw(10) << n
                  << std::setw(15) << std::fixed << std::setprecision(4) << avg_time
                  << std::setw(15) << std::fixed << std::setprecision(2) << gflops
                  << std::endl;
    }

    return 0;
}