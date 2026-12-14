#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t fp8_cutlass_sm70_workspace_bytes(std::int32_t n, std::int32_t k,
                                                            std::int32_t cols);

// Row-scaled E4M3 Weight x BF16 activations -> contiguous BF16 [n, cols]. Intended for wide-T
// Volta routes; narrow-T paths should keep the packed QPN/GEMV implementations.
void fp8_cutlass_sm70_launch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                             cudaStream_t stream);

// Row ranges [row_begin, row_begin + rows) of x . w^T (row-scaled) written straight to their own
// contiguous BF16 {rows, cols} outputs from one weight dequantization (no projected plane, no split
// copy). Bit-identical to the full launch followed by a split. Opt-in: NINFER_NVFP4_DIRECT_SPLIT=1.
struct Fp8RowSegment {
    int row_begin;
    int rows;
    Tensor* out;
};
[[nodiscard]] bool fp8_cutlass_sm70_direct_split_enabled() noexcept;
void fp8_cutlass_sm70_segments_launch(const Tensor& x, const Weight& w,
                                      const Fp8RowSegment* segments, int segment_count,
                                      WorkspaceArena& ws, cudaStream_t stream);

} // namespace ninfer::ops::detail
