// cuda_backend.cu: the batch pair filter on the GPU.
//
// The kernel is filter_one<T>, i.e. pair_query<T> from pairquery.hpp: the very source
// the CPU compiles.  It is built with --fmad=false, so the float32 results are
// bit-identical to the host's float32 reference (tests/test_gpu.py checks that).
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

#include "fabclash/gpu.hpp"

namespace fc {
namespace {

template <class T>
__global__ void filter_kernel(const BvhNodeT<T>* nodes, const T* tris, const u32* node_off, const u32* tri_off, const FilterPair* pairs,
                              u32 n, u32 max_visits, u8* flags) {
    const u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const FilterPair p = pairs[k];
    const MeshViewT<T> A{nodes + node_off[p.mesh_a], tris + 9 * static_cast<size_t>(tri_off[p.mesh_a])};
    const MeshViewT<T> B{nodes + node_off[p.mesh_b], tris + 9 * static_cast<size_t>(tri_off[p.mesh_b])};
    PairStackEntry<T> stack[kFilterStack];
    flags[k] = filter_one<T>(A, B, p, max_visits, stack, kFilterStack);
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + what + ": " + cudaGetErrorString(e));
}

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

template <class T>
void upload(T*& dev, const T* host, size_t n, const char* what) {
    check(cudaMalloc(&dev, std::max<size_t>(n, 1) * sizeof(T)), what);
    if (n) check(cudaMemcpy(dev, host, n * sizeof(T), cudaMemcpyHostToDevice), what);
}

}  // namespace

struct GpuBackend::Impl {
    std::string name;
    std::vector<std::shared_ptr<Mesh>> meshes;
    BvhNodeF* nodes = nullptr;
    float* trif = nullptr;
    BvhNode* nodesd = nullptr;  // the double tree and triangles: uploaded on first fp64 use
    double* trid = nullptr;
    u32* node_off = nullptr;
    u32* tri_off = nullptr;
    FilterPair* pairs = nullptr;
    u8* flags = nullptr;
    size_t cap = 0, bytes = 0, total_tris = 0, total_nodes = 0;

    void free_meshes() {
        cudaFree(nodes);
        cudaFree(trif);
        cudaFree(trid);
        cudaFree(nodesd);
        cudaFree(node_off);
        cudaFree(tri_off);
        nodes = nullptr;
        trif = nullptr;
        trid = nullptr;
        nodesd = nullptr;
        node_off = tri_off = nullptr;
        bytes = 0;
    }
    ~Impl() {
        free_meshes();
        cudaFree(pairs);
        cudaFree(flags);
    }
};

GpuBackend::GpuBackend() : impl_(new Impl) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) throw std::runtime_error("CUDA: no device");
    check(cudaSetDevice(0), "cudaSetDevice");
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    impl_->name = prop.name;
    check(cudaFree(nullptr), "context creation");
}

GpuBackend::~GpuBackend() = default;

std::string GpuBackend::device() const { return impl_->name; }
size_t GpuBackend::mesh_bytes() const { return impl_->bytes; }
size_t GpuBackend::num_meshes() const { return impl_->meshes.size(); }
bool GpuBackend::holds(const std::vector<std::shared_ptr<Mesh>>& meshes) const { return impl_->nodes != nullptr && impl_->meshes == meshes; }

void GpuBackend::set_meshes(const std::vector<std::shared_ptr<Mesh>>& meshes) {
    Impl& d = *impl_;
    d.free_meshes();
    d.meshes = meshes;
    std::vector<u32> node_off(meshes.size()), tri_off(meshes.size());
    size_t nn = 0, nt = 0;
    for (size_t i = 0; i < meshes.size(); ++i) {
        meshes[i]->ensure_float();
        node_off[i] = static_cast<u32>(nn);
        tri_off[i] = static_cast<u32>(nt);
        nn += meshes[i]->nodes.size();
        nt += meshes[i]->num_tris;
    }
    if (nn > 0xFFFFFFFFull || nt > 0xFFFFFFFFull) throw std::runtime_error("CUDA: scene too large for 32-bit offsets");
    std::vector<BvhNodeF> nodes(nn);
    std::vector<float> tris(9 * nt);
    for (size_t i = 0; i < meshes.size(); ++i) {
        std::copy(meshes[i]->nodesf.begin(), meshes[i]->nodesf.end(), nodes.begin() + node_off[i]);
        std::copy(meshes[i]->trif.begin(), meshes[i]->trif.end(), tris.begin() + 9 * static_cast<size_t>(tri_off[i]));
    }
    upload(d.nodes, nodes.data(), nn, "upload nodes");
    upload(d.trif, tris.data(), 9 * nt, "upload triangles");
    upload(d.node_off, node_off.data(), node_off.size(), "upload offsets");
    upload(d.tri_off, tri_off.data(), tri_off.size(), "upload offsets");
    d.total_tris = nt;
    d.total_nodes = nn;
    d.bytes = nn * sizeof(BvhNodeF) + 9 * nt * sizeof(float) + 2 * meshes.size() * sizeof(u32);
}

void GpuBackend::filter(const FilterPair* pairs, size_t n, u8* flags, u32 max_visits, bool fp64, FilterStats* stats) {
    Impl& d = *impl_;
    if (n == 0) return;
    if (!d.nodes) throw std::runtime_error("CUDA: set_meshes() has not been called");
    if (n > 0x7FFFFFFFull) throw std::runtime_error("CUDA: too many pairs for one batch");
    if (fp64 && !d.trid) {
        std::vector<double> tris(9 * d.total_tris);
        size_t off = 0;
        for (const auto& m : d.meshes) {
            std::copy(m->tri.begin(), m->tri.end(), tris.begin() + off);
            off += m->tri.size();
        }
        upload(d.trid, tris.data(), tris.size(), "upload double triangles");
        std::vector<BvhNode> nodes(d.total_nodes);
        off = 0;
        for (const auto& m : d.meshes) {
            std::copy(m->nodes.begin(), m->nodes.end(), nodes.begin() + off);
            off += m->nodes.size();
        }
        upload(d.nodesd, nodes.data(), nodes.size(), "upload double nodes");
        d.bytes += tris.size() * sizeof(double) + nodes.size() * sizeof(BvhNode);
    }
    if (n > d.cap) {
        cudaFree(d.pairs);
        cudaFree(d.flags);
        d.pairs = nullptr;
        d.flags = nullptr;
        d.cap = n + n / 4;
        check(cudaMalloc(&d.pairs, d.cap * sizeof(FilterPair)), "alloc pairs");
        check(cudaMalloc(&d.flags, d.cap), "alloc flags");
    }
    const auto t0 = Clock::now();
    check(cudaMemcpy(d.pairs, pairs, n * sizeof(FilterPair), cudaMemcpyHostToDevice), "upload pairs");
    const auto t1 = Clock::now();
    const unsigned block = 64;
    const unsigned grid = static_cast<unsigned>((n + block - 1) / block);
    if (fp64)
        filter_kernel<double><<<grid, block>>>(d.nodesd, d.trid, d.node_off, d.tri_off, d.pairs, static_cast<u32>(n), max_visits, d.flags);
    else
        filter_kernel<float><<<grid, block>>>(d.nodes, d.trif, d.node_off, d.tri_off, d.pairs, static_cast<u32>(n), max_visits, d.flags);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "kernel");
    const auto t2 = Clock::now();
    check(cudaMemcpy(flags, d.flags, n, cudaMemcpyDeviceToHost), "download flags");
    const auto t3 = Clock::now();
    if (stats) {
        stats->t_upload = secs(t0, t1);
        stats->t_kernel = secs(t1, t2);
        stats->t_download = secs(t2, t3);
    }
}

}  // namespace fc
