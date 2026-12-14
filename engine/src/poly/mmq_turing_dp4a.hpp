// src/poly/mmq_turing_dp4a.hpp - the dp4a variant of llama.cpp's MMQ for Turing sm_75 cards without
// tensor cores (see turing_tc.hpp).  Mmq::fits / split_exact / mul route the MMQ quant types here when
// turing_no_tensor_cores() is true and mmq_turing_dp4a::covers() says the type has a dp4a kernel.
//
// The variant is a second copy of the checkout's mmq.cuh kernels, compiled for sm_75 with the dp4a path
// forced and its symbols kept apart by the #define renaming src/poly/mmq_nvfp4.cu already uses (the
// generated mmq_dp4a_variant.hpp; cmake/strata_poly.cmake writes it and the instance files into the
// build dir).  It is built only for CUDA and only when the architecture list carries sm_75; without it
// Mmq keeps today's MMA build everywhere (the RTX-safe default).  NVFP4 is not covered: on Turing it
// takes its own W4A8 path (mmq_nvfp4.cu), and MXFP4 has no sm_75 tile at all.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::mmq_turing_dp4a {

/// True when `ggml_type` is one of the types this build's dp4a variant instantiates (the K-quants, the
/// I-quants, Q4/Q5/Q8).  Mmq checks this before routing, so MXFP4 and NVFP4 stay on the MMA build.
bool covers(int type);

/// Mmq::fits() with the dp4a variant's tile sizing (its shared memory per tile is the dp4a layout's,
/// smaller than the MMA layout's, so a tile that does not fit the MMA sizing may fit here).
bool fits(int type, int64_t w_rows, int64_t w_cols);

/// Mmq::split_exact() for the dp4a variant: whether a matrix's products are the same to the bit however
/// the rows are split between launches (false where the variant uses stream-k, as it does from Volta).
bool split_exact(int type, int64_t w_rows);

/// Mmq::mul() through the dp4a variant's kernels.  `ctx` is the Mmq's ggml_backend_cuda_context pointer,
/// the rest are Mmq::mul()'s arguments unchanged (its `from` is always null here - Mmq::mul throws on a
/// non-null `from` before it routes).  Throws std::runtime_error.
void mul(void* ctx, const void* w, int type, int64_t w_rows, int64_t w_cols, size_t stride, int n,
         const void* xq, const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows,
         float* dst, int64_t ld_dst, void* stream);

}  // namespace strata::poly::mmq_turing_dp4a