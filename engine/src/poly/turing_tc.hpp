// src/poly/turing_tc.hpp - does this card run llama.cpp's MMQ IMMA path emulated?
//
// Turing (compute capability 7.5) ships as two families that share the arch number.  RTX 20-series
// (TU102/TU104/TU106) has tensor cores, and the mma.sync (IMMA) instructions run at full speed there.
// GTX 16-series and the Quadro T-series (TU116/TU117), plus the TU106-based GTX 1650 / 1660 SUPER that
// NVIDIA sold with the RT and tensor cores fused off, have none.  On those cards the same IMMA
// instructions still execute - no crash, no error - but they are emulated and about three times slower
// than the dp4a path (issue #340: a GTX 1660 Ti measures 1.97 against 6.06 TMAC/s, and 301.7 against
// 193.2 tokens/s on a 6k prompt).  No CUDA or NVML attribute reports tensor-core presence, so this
// helper tells the families apart from the PCI device id (cudaDeviceProp::pciDeviceID), with the
// product name as a second net.
//
// STRATA_POLY_MMQ_TURING=dp4a|mma overrides the answer (auto: detect).  =dp4a also serves the
// STRATA_EMULATE_CC=75 test gate, where a non-Turing card reports cc 7.5 and so has no listed id.
#pragma once

namespace strata::poly {

/// True when the current device is sm_75 without hardware tensor cores - the card where MMQ's IMMA
/// path is emulated and the dp4a variant (mmq_turing_dp4a) is the faster one.  Reads the PCI device id
/// and the name from cudaDeviceProp, cached once per device.  False on HIP builds and on any card that
/// is not sm_75; an unknown sm_75 id keeps today's MMA path (the RTX-safe default).
bool turing_no_tensor_cores();

/// The STRATA_POLY_MMQ_TURING override as set ("dp4a" / "mma"), or null when unset or "auto".  For
/// logging and for tests that need to know the answer was forced rather than detected.
const char* turing_mmq_override();

}  // namespace strata::poly