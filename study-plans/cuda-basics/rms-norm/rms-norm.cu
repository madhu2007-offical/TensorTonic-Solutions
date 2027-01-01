#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ double warp_reduce_sum(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void rms_norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    const float* row_in = input + (size_t)row * N;
    float* row_out = output + (size_t)row * N;

    // 1. Accumulate sum of squares in double to prevent precision drift
    double sum_sq = 0.0;
    for (int col = tid; col < N; col += blockDim.x) {
        double x = static_cast<double>(row_in[col]);
        sum_sq += x * x;
    }

    // 2. Intra-warp reduction
    sum_sq = warp_reduce_sum(sum_sq);

    // 3. Cross-warp reduction via shared memory
    __shared__ double shared[32];
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    if (lane == 0) {
        shared[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        sum_sq = (lane < num_warps) ? shared[lane] : 0.0;
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) {
            double mean_sq = sum_sq / static_cast<double>(N);
            shared[0] = 1.0 / sqrt(mean_sq + static_cast<double>(eps));
        }
    }
    __syncthreads();

    double inv_rms = shared[0];

    // 4. Normalize and scale, then cast back to float
    for (int col = tid; col < N; col += blockDim.x) {
        double val = static_cast<double>(row_in[col]) * inv_rms * static_cast<double>(gamma[col]);
        row_out[col] = static_cast<float>(val);
    }
}

extern "C" void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    if (M <= 0 || N <= 0) return;
    int threads = 256;
    dim3 blocks(M);
    rms_norm_kernel<<<blocks, threads>>>(input, gamma, output, M, N, eps);
    cudaDeviceSynchronize();
}