#include "fabclash/filter.hpp"

#include <stdexcept>

#include "fabclash/parallel.hpp"

namespace fc {

void filter_pairs_cpu(const std::vector<std::shared_ptr<Mesh>>& meshes, const FilterPair* pairs, size_t n, u8* flags, u32 max_visits,
                      int threads) {
    for (const auto& m : meshes)
        if (m->trif.size() != m->tri.size() || m->nodesf.size() != m->nodes.size())
            throw std::logic_error("filter_pairs_cpu: call Mesh::ensure_float() first");
    ThreadPool::acquire(threads)->parallel_for(n, 16, [&](int, size_t k) {
        const FilterPair& p = pairs[k];
        PairStackEntry<float> stack[kFilterStack];
        flags[k] = filter_one<float>(meshes[p.mesh_a]->viewf(), meshes[p.mesh_b]->viewf(), p, max_visits, stack, kFilterStack);
    });
}

}  // namespace fc
