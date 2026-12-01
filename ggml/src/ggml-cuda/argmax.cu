#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

static __device__ __forceinline__ void argmax_reduce_update(float & maxval, int32_t & argmax, const float val, const int32_t col) {
    if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
        maxval = val;
        argmax = col;
    }
}

static __global__ void argmax_stage1_f32(
        const float * __restrict__ x,
        float * __restrict__ tmp_val,
        int32_t * __restrict__ tmp_idx,
        const int64_t ncols,
        const int64_t n_splits) {
    const int64_t row   = blockIdx.y;
    const int64_t split = blockIdx.x;
    const float * rowx  = x + row * ncols;

    float   maxval = -FLT_MAX;
    int32_t argmax = -1;

    if ((((uintptr_t) rowx & 15) == 0) && ((ncols & 3) == 0)) {
        const float4 * rowx4 = (const float4 *) rowx;
        const int64_t ncols4 = ncols >> 2;
        const int64_t stride = n_splits * blockDim.x;
        for (int64_t idx4 = split * blockDim.x + threadIdx.x; idx4 < ncols4; idx4 += stride) {
            const float4 v = rowx4[idx4];
            const int32_t base = (int32_t) (idx4 << 2);
            argmax_reduce_update(maxval, argmax, v.x, base);
            argmax_reduce_update(maxval, argmax, v.y, base + 1);
            argmax_reduce_update(maxval, argmax, v.z, base + 2);
            argmax_reduce_update(maxval, argmax, v.w, base + 3);
        }
    } else {
        const int64_t stride = n_splits * blockDim.x;
        for (int64_t col = split * blockDim.x + threadIdx.x; col < ncols; col += stride) {
            argmax_reduce_update(maxval, argmax, rowx[col], (int32_t) col);
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float   val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int32_t col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        argmax_reduce_update(maxval, argmax, val, col);
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        __shared__ float   s_val[32];
        __shared__ int32_t s_idx[32];
        if (lane_id == 0) {
            s_val[warp_id] = maxval;
            s_idx[warp_id] = argmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            maxval = (lane_id < n_warps) ? s_val[lane_id] : -FLT_MAX;
            argmax = (lane_id < n_warps) ? s_idx[lane_id] : -1;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float   val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int32_t col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                argmax_reduce_update(maxval, argmax, val, col);
            }
        }
    }
    if (warp_id == 0 && lane_id == 0) {
        tmp_val[row * n_splits + split] = maxval;
        tmp_idx[row * n_splits + split] = argmax;
    }
}

static __global__ void argmax_stage2_f32(
        const float * __restrict__ tmp_val,
        const int32_t * __restrict__ tmp_idx,
        int32_t * __restrict__ dst,
        const int64_t n_splits) {
    const int64_t row = blockIdx.x;
    const float   * rv = tmp_val + row * n_splits;
    const int32_t * ri = tmp_idx + row * n_splits;

    float   maxval = -FLT_MAX;
    int32_t argmax = -1;
    for (int64_t i = threadIdx.x; i < n_splits; i += blockDim.x) {
        argmax_reduce_update(maxval, argmax, rv[i], ri[i]);
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float   val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int32_t col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        argmax_reduce_update(maxval, argmax, val, col);
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        __shared__ float   s_val[32];
        __shared__ int32_t s_idx[32];
        if (lane_id == 0) {
            s_val[warp_id] = maxval;
            s_idx[warp_id] = argmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            maxval = (lane_id < n_warps) ? s_val[lane_id] : -FLT_MAX;
            argmax = (lane_id < n_warps) ? s_idx[lane_id] : -1;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float   val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int32_t col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                argmax_reduce_update(maxval, argmax, val, col);
            }
        }
    }
    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    if (ne00 >= 32768 && nrows <= 65535) {
        const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        const int64_t n_splits = std::min<int64_t>(nsm * 2, (ne00 + 1023) / 1024);
        ggml_cuda_pool_alloc<float>   tmp_val_alloc(ctx.pool(), (size_t) nrows * n_splits);
        ggml_cuda_pool_alloc<int32_t> tmp_idx_alloc(ctx.pool(), (size_t) nrows * n_splits);
        const dim3 grid1((unsigned) n_splits, (unsigned) nrows, 1);
        argmax_stage1_f32<<<grid1, 256, 0, stream>>>(src0_d, tmp_val_alloc.get(), tmp_idx_alloc.get(), ne00, n_splits);
        const int64_t n_threads_s2 = std::min<int64_t>(1024, ((n_splits + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE);
        argmax_stage2_f32<<<(unsigned) nrows, (unsigned) n_threads_s2, 0, stream>>>(tmp_val_alloc.get(), tmp_idx_alloc.get(), dst_d, n_splits);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
