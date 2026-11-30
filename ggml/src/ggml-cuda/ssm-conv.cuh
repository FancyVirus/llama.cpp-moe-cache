#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);
void ggml_cuda_op_ssm_conv_state_d4(ggml_backend_cuda_context & ctx,
    const ggml_tensor * past, const ggml_tensor * xin, const ggml_tensor * w,
    ggml_tensor * cell, ggml_tensor * out, bool apply_silu);

void ggml_cuda_op_ssm_conv_state_replay_d4(ggml_backend_cuda_context & ctx,
    const ggml_tensor * hist, const ggml_tensor * win_cols, const ggml_tensor * xin,
    const ggml_tensor * w, ggml_tensor * hist_dst, ggml_tensor * out, int shift, bool apply_silu);
