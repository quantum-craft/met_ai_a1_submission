// gpu.hpp: CUDA implementation of the batch pair filter (see filter.hpp).
//
// The device holds one copy of every asset (BVH nodes + float32 triangles); a check
// uploads only the list of candidate pairs (64 bytes each) and downloads one byte per
// pair.  One GPU thread traverses one pair.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "filter.hpp"

namespace fc {

class GpuBackend {
   public:
    GpuBackend();  // throws std::runtime_error when no usable CUDA device is present
    ~GpuBackend();
    GpuBackend(const GpuBackend&) = delete;
    GpuBackend& operator=(const GpuBackend&) = delete;

    std::string device() const;
    size_t mesh_bytes() const;  // device memory held by the assets

    // Upload the assets (replaces what was there).  Indices in FilterPair refer to this list.
    void set_meshes(const std::vector<std::shared_ptr<Mesh>>& meshes);
    size_t num_meshes() const;
    bool holds(const std::vector<std::shared_ptr<Mesh>>& meshes) const;  // exactly these assets are uploaded

    // fp64 = true runs the same kernel in double precision; it exists to measure what
    // double precision costs on the device.
    void filter(const FilterPair* pairs, size_t n, u8* flags, u32 max_visits, bool fp64, FilterStats* stats);

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fc
