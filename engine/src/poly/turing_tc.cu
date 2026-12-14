// src/poly/turing_tc.cu - see the header.  Pure host: cudaGetDeviceProperties, no device code.
#include "turing_tc.hpp"

#include "common.cuh"  // GGML_CUDA_MAX_DEVICES, ggml_cuda_get_device

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(GGML_USE_HIP)

namespace strata::poly {
bool turing_no_tensor_cores() { return false; }  // the question is NVIDIA Turing's; AMD picks its own path
const char* turing_mmq_override() { return nullptr; }
}  // namespace strata::poly

#else

namespace {

// NVIDIA (vendor 10de) sm_75 device ids without hardware tensor cores, as inclusive [lo, hi] ranges.
// TU117 and TU116 never had tensor cores (GTX 16-series, MX450/MX550, the Quadro T-series, the CMP
// mining cards); the two TU106 ids are the GTX 1650 and the 1660 SUPER that NVIDIA sold with the RT and
// tensor cores fused off (TechPowerUp and in-the-wild GPU-z reports; the 1660 SUPER's provenance is
// unclear, but dp4a on a tensor-core card is only slower, never wrong, so listing it is the safe side).
// Every other sm_75 id - RTX 20-series, Quadro RTX, Tesla T4/T10 - has tensor cores and is not listed:
// an unknown sm_75 id keeps today's MMA path.  Source: the pci.ids 10de block; see issue #340.
constexpr unsigned kNoTensorCorePci[][2] = {
    {0x1f09, 0x1f0a},  // TU106  [GeForce GTX 1660 SUPER / GTX 1650]  (tensor cores fused off)
    {0x1f81, 0x1f83},  // TU117  [GeForce GTX 1650 / GTX 1630]
    {0x1f91, 0x1f9d},  // TU117M [GeForce GTX 1650 Mobile / Max-Q, MX450]
    {0x1f9f, 0x1fa1},  // TU117M [GeForce MX550]
    {0x1fae, 0x1fae},  // TU117GL
    {0x1fb0, 0x1fbf},  // TU117GL[M] [Quadro T1000 / T600 / T500 / T400 / T2000 / T1200]
    {0x1fd9, 0x1fd9},  // TU117BM [GeForce GTX 1650 Mobile Refresh]
    {0x1fdd, 0x1fdd},  // TU117BM [GeForce GTX 1650 Mobile Refresh]
    {0x1ff0, 0x1ff0},  // TU117GL [T1000 8GB]
    {0x1ff2, 0x1ff2},  // TU117GL [T400 4GB / T400E]
    {0x1ff9, 0x1ff9},  // TU117GLM [Quadro T1000 Mobile]
    {0x2182, 0x2189},  // TU116  [GeForce GTX 1660 Ti / 1660 / 1650 SUPER / 1650, CMP 30HX]
    {0x2191, 0x2192},  // TU116M [GeForce GTX 1660 Ti / 1650 Ti Mobile]
    {0x21ae, 0x21ae},  // TU116GL
    {0x21bf, 0x21bf},  // TU116GL
    {0x21c2, 0x21c4},  // TU116  [GeForce GTX 1660 SUPER]
    {0x21d1, 0x21d1},  // TU116BM [GeForce GTX 1660 Ti Mobile]
};

bool pci_without_tensor_cores(unsigned id) {
    for (const auto& r : kNoTensorCorePci)
        if (id >= r[0] && id <= r[1]) return true;
    return false;
}

// The product name, a second net for a bare or rebranded id pci.ids does not list.  "GTX 16" covers the
// whole 16-series; MX450 and MX550 are TU117 laptop chips that do not say "GTX".  The Quadro T-series
// are TU117 and the id ranges above catch them - their names ("T1000" and the like) are too short to
// match without false positives.
bool name_without_tensor_cores(const char* name) {
    if (name == nullptr) return false;
    const std::string n(name);
    return n.find("GTX 16") != std::string::npos || n.find("MX450") != std::string::npos ||
           n.find("MX550") != std::string::npos;
}

bool device_without_tensor_cores(int id) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) return false;
    if (prop.major != 7 || prop.minor != 5) return false;  // only the sm_75 family this question is about
    return pci_without_tensor_cores(prop.pciDeviceID & 0xffffu) || name_without_tensor_cores(prop.name);
}

// One table for every device, filled on first use (the engine picks its device once, as ggml_cuda_info
// does).  Function-local static: thread-safe init, no per-launch cost after the first call.
const std::vector<char>& table() {
    static const std::vector<char> t = [] {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
        if (n > GGML_CUDA_MAX_DEVICES) n = GGML_CUDA_MAX_DEVICES;
        std::vector<char> v(static_cast<size_t>(GGML_CUDA_MAX_DEVICES), 0);
        for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = device_without_tensor_cores(i) ? 1 : 0;
        return v;
    }();
    return t;
}

}  // namespace

namespace strata::poly {

const char* turing_mmq_override() {
    static const char* mode = []() -> const char* {
        const char* v = std::getenv("STRATA_POLY_MMQ_TURING");
        if (v == nullptr) return nullptr;
        if (std::strcmp(v, "auto") == 0) return nullptr;
        return v;  // "dp4a" or "mma"; turing_no_tensor_cores() compares, an unknown value detects
    }();
    return mode;
}

bool turing_no_tensor_cores() {
    if (const char* mode = turing_mmq_override(); mode != nullptr) {
        if (std::strcmp(mode, "dp4a") == 0) return true;
        if (std::strcmp(mode, "mma") == 0) return false;
        // an unknown value: fall through to detection rather than guess
    }
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return false;
    return table()[static_cast<size_t>(dev)] != 0;
}

}  // namespace strata::poly

#endif  // GGML_USE_HIP