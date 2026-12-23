// bvh.cpp: binned-SAH BVH construction.
//
// Objects are rigid, so each asset's BVH is built once and reused by every instance
// and every frame.  Build time is therefore off the critical path and we spend it on
// tree quality (SAH) rather than build speed (LBVH): traversal cost is what matters.
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "fabclash/mesh.hpp"

namespace fc {
namespace {

constexpr int kBins = 16;
// Past this depth we stop trusting SAH and split at the median, which bounds the
// total depth (and with it the traversal stack) by kDepthLimit + log2(n).
constexpr int kDepthLimit = 48;

inline double half_area(const double* lo, const double* hi) {
    const double dx = hi[0] - lo[0], dy = hi[1] - lo[1], dz = hi[2] - lo[2];
    return dx * dy + dy * dz + dz * dx;
}

struct Task {
    u32 node, first, count;
    int depth;
};

struct Bin {
    double lo[3], hi[3];
    u32 n;
};

}  // namespace

void build_bvh(const Box3d* boxes, u32 n, int max_leaf, std::vector<BvhNode>& nodes, std::vector<u32>& order, int& out_depth) {
    if (n == 0) throw std::invalid_argument("build_bvh: empty primitive set");
    max_leaf = std::max(1, std::min(max_leaf, 64));
    const double inf = std::numeric_limits<double>::infinity();

    order.resize(n);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<double> cen(3 * static_cast<size_t>(n));
    for (u32 i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) cen[3 * static_cast<size_t>(i) + k] = 0.5 * (boxes[i].lo[k] + boxes[i].hi[k]);

    nodes.clear();
    nodes.reserve(2 * static_cast<size_t>(n));
    nodes.push_back(BvhNode{});
    std::vector<Task> st;
    st.push_back(Task{0, 0, n, 1});
    out_depth = 0;

    while (!st.empty()) {
        const Task t = st.back();
        st.pop_back();

        double lo[3] = {inf, inf, inf}, hi[3] = {-inf, -inf, -inf};
        double clo[3] = {inf, inf, inf}, chi[3] = {-inf, -inf, -inf};
        for (u32 i = t.first; i < t.first + t.count; ++i) {
            const u32 id = order[i];
            const Box3d& b = boxes[id];
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], b.lo[k]);
                hi[k] = std::max(hi[k], b.hi[k]);
                const double c = cen[3 * static_cast<size_t>(id) + k];
                clo[k] = std::min(clo[k], c);
                chi[k] = std::max(chi[k], c);
            }
        }
        for (int k = 0; k < 3; ++k) {
            nodes[t.node].lo[k] = lo[k];
            nodes[t.node].hi[k] = hi[k];
        }
        out_depth = std::max(out_depth, t.depth);

        if (t.count <= static_cast<u32>(max_leaf)) {
            nodes[t.node].left = t.first;
            nodes[t.node].count = t.count;
            continue;
        }

        int axis = 0;
        if (chi[1] - clo[1] > chi[axis] - clo[axis]) axis = 1;
        if (chi[2] - clo[2] > chi[axis] - clo[axis]) axis = 2;
        const double ext = chi[axis] - clo[axis];

        u32 mid = t.first;
        bool median = !(ext > 0.0) || t.depth >= kDepthLimit;
        if (!median) {
            Bin bins[kBins];
            for (auto& b : bins) {
                for (int k = 0; k < 3; ++k) {
                    b.lo[k] = inf;
                    b.hi[k] = -inf;
                }
                b.n = 0;
            }
            const double scale = kBins / ext;
            auto bin_of = [&](u32 id) {
                const int b = static_cast<int>((cen[3 * static_cast<size_t>(id) + axis] - clo[axis]) * scale);
                return b < 0 ? 0 : (b >= kBins ? kBins - 1 : b);
            };
            for (u32 i = t.first; i < t.first + t.count; ++i) {
                const u32 id = order[i];
                Bin& b = bins[bin_of(id)];
                for (int k = 0; k < 3; ++k) {
                    b.lo[k] = std::min(b.lo[k], boxes[id].lo[k]);
                    b.hi[k] = std::max(b.hi[k], boxes[id].hi[k]);
                }
                ++b.n;
            }
            double rarea[kBins];
            u32 rcnt[kBins];
            {
                double l[3] = {inf, inf, inf}, h[3] = {-inf, -inf, -inf};
                u32 c = 0;
                for (int i = kBins - 1; i >= 1; --i) {
                    if (bins[i].n) {
                        for (int k = 0; k < 3; ++k) {
                            l[k] = std::min(l[k], bins[i].lo[k]);
                            h[k] = std::max(h[k], bins[i].hi[k]);
                        }
                        c += bins[i].n;
                    }
                    rarea[i] = c ? half_area(l, h) : 0.0;
                    rcnt[i] = c;
                }
            }
            double best = inf;
            int bestk = -1;
            {
                double l[3] = {inf, inf, inf}, h[3] = {-inf, -inf, -inf};
                u32 c = 0;
                for (int i = 0; i < kBins - 1; ++i) {
                    if (bins[i].n) {
                        for (int k = 0; k < 3; ++k) {
                            l[k] = std::min(l[k], bins[i].lo[k]);
                            h[k] = std::max(h[k], bins[i].hi[k]);
                        }
                        c += bins[i].n;
                    }
                    if (c == 0 || rcnt[i + 1] == 0) continue;
                    const double cost = half_area(l, h) * c + rarea[i + 1] * rcnt[i + 1];
                    if (cost < best) {
                        best = cost;
                        bestk = i;
                    }
                }
            }
            if (bestk < 0) {
                median = true;
            } else {
                const auto b = order.begin() + t.first;
                const auto e = b + t.count;
                const auto it = std::partition(b, e, [&](u32 id) { return bin_of(id) <= bestk; });
                mid = static_cast<u32>(it - order.begin());
                if (mid == t.first || mid == t.first + t.count) median = true;
            }
        }
        if (median) {
            mid = t.first + t.count / 2;
            const auto b = order.begin() + t.first;
            std::nth_element(b, order.begin() + mid, b + t.count, [&](u32 x, u32 y) {
                return cen[3 * static_cast<size_t>(x) + axis] < cen[3 * static_cast<size_t>(y) + axis];
            });
        }

        const u32 child = static_cast<u32>(nodes.size());
        nodes.push_back(BvhNode{});
        nodes.push_back(BvhNode{});
        nodes[t.node].left = child;
        nodes[t.node].count = 0;
        st.push_back(Task{child + 1, mid, t.first + t.count - mid, t.depth + 1});
        st.push_back(Task{child, t.first, mid - t.first, t.depth + 1});
    }
}

}  // namespace fc
