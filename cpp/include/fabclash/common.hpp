// fabclash - exact collision / clearance checking for mesh-based digital twins.
// common.hpp: portability macros and scalar helpers shared by CPU and CUDA code.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

// Every geometric kernel in this library is a header-only template marked FC_HD so
// that the *same source* is compiled for the CPU (double) and for CUDA (float or
// double).  That is what lets us claim the GPU path runs the same algorithm.
#if defined(__CUDACC__)
#define FC_HD __host__ __device__
#else
#define FC_HD
#endif

namespace fc {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

FC_HD inline float fc_sqrt(float x) { return sqrtf(x); }
FC_HD inline double fc_sqrt(double x) { return sqrt(x); }
FC_HD inline float fc_abs(float x) { return fabsf(x); }
FC_HD inline double fc_abs(double x) { return fabs(x); }

template <class T>
FC_HD inline T fc_min(T a, T b) { return b < a ? b : a; }
template <class T>
FC_HD inline T fc_max(T a, T b) { return a < b ? b : a; }

// "Infinity" that is safe to square-compare against and usable in device code.
FC_HD inline float fc_huge(float) { return 3.0e38f; }
FC_HD inline double fc_huge(double) { return 1.0e300; }

}  // namespace fc
