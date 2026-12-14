#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t nvfp4_cutlass_sm70_workspace_bytes(std::int32_t n, std::int32_t k,
                                                              std::int32_t cols);
void nvfp4_cutlass_sm70_launch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                               cudaStream_t stream);

// Prefill-width SwiGLU: x {k, cols} BF16, w the fused gate/up weight (n = 2 * out rows), out
// {n / 2, cols} BF16. Gate and up stay FP32 through silu(gate) * up, so the output is rounded
// once like the decode-width split route; rounding both to BF16 first compounds to more than one
// output ULP.
[[nodiscard]] std::size_t nvfp4_linear_swiglu_cutlass_sm70_workspace_bytes(std::int32_t n,
                                                                           std::int32_t k,
                                                                           std::int32_t cols);
void nvfp4_linear_swiglu_cutlass_sm70_launch(const Tensor& x, const Weight& w, Tensor& out,
                                             WorkspaceArena& ws, cudaStream_t stream);

// Rows [0, first_rows) of x . w^T into `first` {first_rows, cols}, the rest into `second`, from one
// weight dequantization (no projected plane, no split copy). Opt-in: NINFER_NVFP4_DIRECT_SPLIT=1.
[[nodiscard]] bool nvfp4_cutlass_sm70_direct_split_enabled() noexcept;
void nvfp4_cutlass_sm70_split2_launch(const Tensor& x, const Weight& w, std::int32_t first_rows,
                                      Tensor& first, Tensor& second, WorkspaceArena& ws,
                                      cudaStream_t stream);

// residual {n, cols} += x . w^T with the residual add in the GEMM epilogue (bit-identical to the
// CUTLASS BF16 output followed by residual_add). Opt-in: NINFER_NVFP4_FUSED_RESIDUAL=1.
[[nodiscard]] bool nvfp4_cutlass_sm70_fused_residual_enabled() noexcept;
void nvfp4_cutlass_sm70_add_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                   WorkspaceArena& ws, cudaStream_t stream);

// Prefill-width fused MLP for Qwen3.8-27B NVFP4 (VoltaQpnPrepacked): residual += down(SwiGLU(
// gate_up(x))), bit-identical to linear_swiglu + linear_add on the CUTLASS routes, with the weight
// dequantization overlapped on a side stream. Opt-in: NINFER_NVFP4_FUSED_MLP=1.
[[nodiscard]] bool nvfp4_mlp_cutlass_sm70_enabled() noexcept;
[[nodiscard]] bool nvfp4_mlp_cutlass_sm70_supported(const Weight& gate_up, const Weight& down,
                                                    std::int32_t cols);
[[nodiscard]] std::size_t nvfp4_mlp_cutlass_sm70_workspace_bytes(std::int32_t n, std::int32_t k,
                                                                 std::int32_t cols);
void nvfp4_mlp_cutlass_sm70_launch(const Tensor& x, const Weight& gate_up, const Weight& down,
                                   Tensor& residual, WorkspaceArena& ws, cudaStream_t stream);

// T=1 prepack-GEMV route for the down projection with in-place residual add.
void nvfp4_linear_add_gemv_t1_sm70_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                          WorkspaceArena& ws, cudaStream_t stream);
[[nodiscard]] std::size_t nvfp4_linear_add_gemv_t1_sm70_workspace_bytes(std::int32_t output_rows,
                                                                        std::int32_t input_rows);

} // namespace ninfer::ops::detail
