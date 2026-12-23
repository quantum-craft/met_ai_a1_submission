// tlas.hpp: the top-level acceleration structure, a dynamic AABB tree over object
// boxes (one leaf per placed object).
//
// Insert / remove / update are O(log N) with no global rebuild, which is what an
// interactive editor needs: dragging one object touches one root-to-leaf path.  The
// design follows the dynamic AABB trees of Box2D (b2DynamicTree) and Bullet
// (btDbvt): surface-area-guided insertion plus AVL-style rotations to bound height.
#pragma once

#include <algorithm>
#include <vector>

#include "mesh.hpp"

namespace fc {

class DynamicTree {
   public:
    static constexpr i32 kNull = -1;

    i32 insert(const Box3d& box, u32 item);  // returns a proxy handle
    void remove(i32 proxy);
    void update(i32 proxy, const Box3d& box);
    void clear();

    size_t size() const { return count_; }
    int height() const { return root_ == kNull ? 0 : nodes_[root_].height; }
    // Sum of inner-node surface areas over the root area: the SAH cost of the tree
    // (lower is better); used to monitor quality degradation under edits.
    double cost() const;
    // Structural self-check (parent links, heights, enclosure); for tests.
    bool validate() const;

    // Static scans can augment the dynamic tree without changing node layout.
    // Invalidate the entire side array on any geometry/topology/rule change.
    struct Span { double lo, hi; };
    bool projected() const { return !spans_.empty(); }
    template<class F> void project(F measure) {
        if (root_ == kNull) return;
        std::vector<Span> next(nodes_.size());
        auto fill = [&](auto& self, i32 i) -> Span {
            const auto& n = nodes_[i];
            if (n.c1 == kNull) return next[i] = measure(n.item);
            const Span a = self(self, n.c1), b = self(self, n.c2);
            return next[i] = {std::min(a.lo,b.lo), std::max(a.hi,b.hi)};
        };
        fill(fill, root_);
        spans_.swap(next);
    }

    // Calls f(item) for every leaf whose box overlaps `box`.  Read-only, so any number
    // of threads may query concurrently as long as nobody mutates the tree.
    template <class F>
    void query(const Box3d& box, F&& f, i32 projection = kNull) const {
        if (root_ == kNull) return;
        i32 stack[256];
        int sp = 0;
        stack[sp++] = root_;
        while (sp > 0) {
            const i32 index = stack[--sp];
            const Node& n = nodes_[index];
            if (n.box.lo[0] > box.hi[0] || n.box.hi[0] < box.lo[0] || n.box.lo[1] > box.hi[1] || n.box.hi[1] < box.lo[1] ||
                n.box.lo[2] > box.hi[2] || n.box.hi[2] < box.lo[2])
                continue;
            if (projection != kNull && (spans_[index].lo > spans_[projection].hi || spans_[index].hi < spans_[projection].lo))
                continue;
            if (n.c1 == kNull) {
                f(n.item);
            } else if (sp + 2 <= 256) {
                stack[sp++] = n.c1;
                stack[sp++] = n.c2;
            } else {
                query_subtree(n.c1, box, f);  // unreachable for balanced trees; kept for safety
                query_subtree(n.c2, box, f);
            }
        }
    }

   private:
    struct Node {
        Box3d box;
        i32 parent;  // doubles as the free-list link
        i32 c1, c2;  // kNull for leaves
        i32 height;  // 0 for leaves, -1 for free nodes
        u32 item;
    };

    template <class F>
    void query_subtree(i32 i, const Box3d& box, F&& f) const {
        const Node& n = nodes_[i];
        if (n.box.lo[0] > box.hi[0] || n.box.hi[0] < box.lo[0] || n.box.lo[1] > box.hi[1] || n.box.hi[1] < box.lo[1] ||
            n.box.lo[2] > box.hi[2] || n.box.hi[2] < box.lo[2])
            return;
        if (n.c1 == kNull) {
            f(n.item);
        } else {
            query_subtree(n.c1, box, f);
            query_subtree(n.c2, box, f);
        }
    }

    i32 alloc();
    void release(i32 i);
    void insert_leaf(i32 leaf);
    void remove_leaf(i32 leaf);
    i32 balance(i32 a);
    void refit_up(i32 i);

    std::vector<Span> spans_;
    std::vector<Node> nodes_;
    i32 root_ = kNull;
    i32 free_ = kNull;
    size_t count_ = 0;
};

}  // namespace fc
