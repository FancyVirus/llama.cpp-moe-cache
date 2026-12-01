#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    void *    data;        // rollback slot 0
    int64_t   slot_stride; // between rollback slots (0 when K==1)
    ggml_type state_type = GGML_TYPE_F32;

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements

    // optional fused pre-delta L2-norm + repeat-interleave on q and k
    const ggml_tensor * q_override        = nullptr;
    const ggml_tensor * k_override        = nullptr;
    float               l2_eps            = 0.0f;
    bool                repeat_interleave = false;

    // optional fused raw a/b -> beta = sigmoid(b), g = softplus(a + dt) * alog
    const ggml_tensor * raw_a_override    = nullptr;
    const ggml_tensor * raw_b_override    = nullptr;
    const ggml_tensor * ssm_dt_src        = nullptr;
    const ggml_tensor * ssm_a_src         = nullptr;
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);
