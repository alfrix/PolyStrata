// src/poly/mmq_turing_dp4a.cu - see the header.  The kernels are the generated sm_75 dp4a variant:
// cmake/strata_poly.cmake writes mmq_dp4a_variant.hpp (the checkout's mmq.cuh with the dp4a path forced
// and its symbols renamed, the mmq_nvfp4.cu pattern) and one instance file per type into the build dir;
// this file is the bridge Mmq::fits / split_exact / mul call into it.
#include "mmq_turing_dp4a.hpp"

#include "mmq_dp4a_variant.hpp"  // generated: forces the dp4a path, renames mmq.cuh's symbols

#include <stdexcept>
#include <string>

namespace strata::poly::mmq_turing_dp4a {

namespace {

// The types the dp4a variant instantiates (cmake/strata_poly.cmake writes one instance file each).  The
// same list the MMA build uses for its template instances, minus MXFP4 (no sm_75 tile) and NVFP4 (its
// own W4A8 path in mmq_nvfp4.cu).
#define STRATA_POLY_MMQ_TURING_DP4A_TYPES(X)                                                                       \
    X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q8_0) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K)                             \
    X(IQ1_S) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS)

}  // namespace

bool covers(int type) {
    switch ((ggml_type) type) {
#define X(T) case GGML_TYPE_##T: return true;
        STRATA_POLY_MMQ_TURING_DP4A_TYPES(X)
#undef X
        default: return false;
    }
}

// Mmq::fits()'s tile search with the dp4a variant's sizing: ggml_cuda_mmq_get_config and
// mmq_get_nbytes_shared here are the variant's own (this TU includes mmq_dp4a_variant.hpp), whose
// use_mma_data_layout() is false for NVIDIA, so the shared memory per tile is the dp4a layout's.
bool fits(int type, int64_t w_rows, int64_t w_cols) {
    const ggml_type t = (ggml_type) type;
    if (!covers(type)) return false;
    const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (w_cols % ggml_blck_size(t) != 0) return false;
    const bool fallback = w_rows % 128 != 0;
    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(t, J, fallback, dev.cc);
        if (c.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c, dev.cc) <= dev.smpbo) return true;
    }
    return false;
}

bool split_exact(int type, int64_t w_rows) {
    const ggml_type t = (ggml_type) type;
    if (!covers(type)) return false;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool fallback = w_rows % 128 != 0;
    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(t, J, fallback, cc);
        if (c.type != GGML_TYPE_COUNT && c.stream_k) return false;
    }
    return true;
}

// Mmq::mul()'s body, dispatching to the renamed dp4a instantiations.  mmq_args is the checkout's own
// struct (the renaming does not touch it), so the fields are Mmq::mul()'s exactly.
void mul(void* ctx, const void* w, int type, int64_t w_rows, int64_t w_cols, size_t stride, int n,
         const void* xq, const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows,
         float* dst, int64_t ld_dst, void* stream) {
    if (n <= 0 || max_rows <= 0) return;
    const ggml_type t = (ggml_type) type;
    mmq_args a = {};
    a.x = (const char*) w;
    a.type_x = t;
    a.y = (const int*) xq;
    a.ids_dst = ids;
    a.expert_bounds = bounds;
    a.dst = dst;
    a.ncols_x = w_cols;
    a.nrows_x = w_rows;
    a.stride_row_x = w_cols / ggml_blck_size(t);
    a.ncols_y = total_rows;
    a.ncols_dst = total_rows;
    a.nrows_dst = ld_dst;
    a.nchannels_x = n;
    a.nchannels_y = n;
    a.stride_channel_x = (int64_t) (stride / ggml_type_size(t));
    a.nsamples_x = 1;
    a.nsamples_y = 1;
    a.ncols_max = max_rows;
    a.ncols_opt = max_rows;

    auto& c = *(ggml_backend_cuda_context*) ctx;
    const cudaStream_t s = (cudaStream_t) stream;
    switch (t) {
#define X(T)                                                                                                          \
    case GGML_TYPE_##T:                                                                                              \
        strata_poly_dp4a_mul_mat_q_case<GGML_TYPE_##T>(c, a, s);                                                    \
        break;
        STRATA_POLY_MMQ_TURING_DP4A_TYPES(X)
#undef X
        default: throw std::runtime_error("mmq dp4a: tensor type " + std::to_string(type) + " is not built");
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("mmq dp4a product: ") + cudaGetErrorString(e));
}

}  // namespace strata::poly::mmq_turing_dp4a