#include "fabclash/tlas.hpp"

#include <algorithm>

namespace fc {
namespace {

inline Box3d merged(const Box3d& a, const Box3d& b) {
    Box3d r;
    for (int k = 0; k < 3; ++k) {
        r.lo[k] = std::min(a.lo[k], b.lo[k]);
        r.hi[k] = std::max(a.hi[k], b.hi[k]);
    }
    return r;
}
inline double area(const Box3d& b) {
    const double dx = b.hi[0] - b.lo[0], dy = b.hi[1] - b.lo[1], dz = b.hi[2] - b.lo[2];
    return dx * dy + dy * dz + dz * dx;
}
inline bool encloses(const Box3d& outer, const Box3d& inner) {
    for (int k = 0; k < 3; ++k)
        if (inner.lo[k] < outer.lo[k] || inner.hi[k] > outer.hi[k]) return false;
    return true;
}

}  // namespace

i32 DynamicTree::alloc() {
    if (free_ != kNull) {
        const i32 i = free_;
        free_ = nodes_[i].parent;
        return i;
    }
    nodes_.push_back(Node{});
    return static_cast<i32>(nodes_.size() - 1);
}

void DynamicTree::release(i32 i) {
    nodes_[i].parent = free_;
    nodes_[i].height = -1;
    free_ = i;
}

void DynamicTree::clear() {
    spans_.clear();
    nodes_.clear();
    root_ = kNull;
    free_ = kNull;
    count_ = 0;
}

i32 DynamicTree::insert(const Box3d& box, u32 item) {
    spans_.clear();
    const i32 leaf = alloc();
    Node& n = nodes_[leaf];
    n.box = box;
    n.parent = kNull;
    n.c1 = n.c2 = kNull;
    n.height = 0;
    n.item = item;
    insert_leaf(leaf);
    ++count_;
    return leaf;
}

void DynamicTree::remove(i32 proxy) {
    spans_.clear();
    remove_leaf(proxy);
    release(proxy);
    --count_;
}

void DynamicTree::update(i32 proxy, const Box3d& box) {
    spans_.clear();
    remove_leaf(proxy);
    nodes_[proxy].box = box;
    nodes_[proxy].parent = kNull;
    insert_leaf(proxy);
}

void DynamicTree::refit_up(i32 i) {
    while (i != kNull) {
        i = balance(i);
        Node& n = nodes_[i];
        n.height = 1 + std::max(nodes_[n.c1].height, nodes_[n.c2].height);
        n.box = merged(nodes_[n.c1].box, nodes_[n.c2].box);
        i = n.parent;
    }
}

void DynamicTree::insert_leaf(i32 leaf) {
    if (root_ == kNull) {
        root_ = leaf;
        nodes_[leaf].parent = kNull;
        return;
    }
    // Descend to the sibling that minimises the increase in total surface area.
    const Box3d lb = nodes_[leaf].box;
    i32 index = root_;
    while (nodes_[index].c1 != kNull) {
        const Node& n = nodes_[index];
        const double a = area(n.box);
        const double combined = area(merged(n.box, lb));
        const double cost = 2.0 * combined;                 // make a new parent here
        const double inherit = 2.0 * (combined - a);        // price of pushing the leaf further down
        auto child_cost = [&](i32 c) {
            const Node& ch = nodes_[c];
            const double u = area(merged(ch.box, lb));
            return ch.c1 == kNull ? u + inherit : (u - area(ch.box)) + inherit;
        };
        const double c1 = child_cost(n.c1), c2 = child_cost(n.c2);
        if (cost < c1 && cost < c2) break;
        index = c1 < c2 ? n.c1 : n.c2;
    }
    const i32 sibling = index;
    const i32 old_parent = nodes_[sibling].parent;
    const i32 new_parent = alloc();  // may reallocate nodes_: no references held across this
    {
        Node& p = nodes_[new_parent];
        p.parent = old_parent;
        p.box = merged(lb, nodes_[sibling].box);
        p.height = nodes_[sibling].height + 1;
        p.c1 = sibling;
        p.c2 = leaf;
        p.item = 0;
    }
    nodes_[sibling].parent = new_parent;
    nodes_[leaf].parent = new_parent;
    if (old_parent != kNull) {
        if (nodes_[old_parent].c1 == sibling)
            nodes_[old_parent].c1 = new_parent;
        else
            nodes_[old_parent].c2 = new_parent;
    } else {
        root_ = new_parent;
    }
    refit_up(nodes_[leaf].parent);
}

void DynamicTree::remove_leaf(i32 leaf) {
    if (leaf == root_) {
        root_ = kNull;
        return;
    }
    const i32 parent = nodes_[leaf].parent;
    const i32 grand = nodes_[parent].parent;
    const i32 sibling = nodes_[parent].c1 == leaf ? nodes_[parent].c2 : nodes_[parent].c1;
    if (grand != kNull) {
        if (nodes_[grand].c1 == parent)
            nodes_[grand].c1 = sibling;
        else
            nodes_[grand].c2 = sibling;
        nodes_[sibling].parent = grand;
        release(parent);
        refit_up(grand);
    } else {
        root_ = sibling;
        nodes_[sibling].parent = kNull;
        release(parent);
    }
}

// AVL-style rotation: if one subtree of A is more than one level taller than the
// other, promote its root.  Returns the index of the subtree's new root.
i32 DynamicTree::balance(i32 iA) {
    Node& A = nodes_[iA];
    if (A.c1 == kNull || A.height < 2) return iA;
    const i32 iB = A.c1, iC = A.c2;
    Node& B = nodes_[iB];
    Node& C = nodes_[iC];
    const int bal = C.height - B.height;

    if (bal > 1) {  // C is too tall: rotate C up
        const i32 iF = C.c1, iG = C.c2;
        Node& F = nodes_[iF];
        Node& G = nodes_[iG];
        C.c1 = iA;
        C.parent = A.parent;
        A.parent = iC;
        if (C.parent != kNull) {
            if (nodes_[C.parent].c1 == iA)
                nodes_[C.parent].c1 = iC;
            else
                nodes_[C.parent].c2 = iC;
        } else {
            root_ = iC;
        }
        if (F.height > G.height) {
            C.c2 = iF;
            A.c2 = iG;
            G.parent = iA;
            A.box = merged(B.box, G.box);
            C.box = merged(A.box, F.box);
            A.height = 1 + std::max(B.height, G.height);
            C.height = 1 + std::max(A.height, F.height);
        } else {
            C.c2 = iG;
            A.c2 = iF;
            F.parent = iA;
            A.box = merged(B.box, F.box);
            C.box = merged(A.box, G.box);
            A.height = 1 + std::max(B.height, F.height);
            C.height = 1 + std::max(A.height, G.height);
        }
        return iC;
    }
    if (bal < -1) {  // B is too tall: rotate B up
        const i32 iD = B.c1, iE = B.c2;
        Node& D = nodes_[iD];
        Node& E = nodes_[iE];
        B.c1 = iA;
        B.parent = A.parent;
        A.parent = iB;
        if (B.parent != kNull) {
            if (nodes_[B.parent].c1 == iA)
                nodes_[B.parent].c1 = iB;
            else
                nodes_[B.parent].c2 = iB;
        } else {
            root_ = iB;
        }
        if (D.height > E.height) {
            B.c2 = iD;
            A.c1 = iE;
            E.parent = iA;
            A.box = merged(C.box, E.box);
            B.box = merged(A.box, D.box);
            A.height = 1 + std::max(C.height, E.height);
            B.height = 1 + std::max(A.height, D.height);
        } else {
            B.c2 = iE;
            A.c1 = iD;
            D.parent = iA;
            A.box = merged(C.box, D.box);
            B.box = merged(A.box, E.box);
            A.height = 1 + std::max(C.height, D.height);
            B.height = 1 + std::max(A.height, E.height);
        }
        return iB;
    }
    return iA;
}

double DynamicTree::cost() const {
    if (root_ == kNull) return 0.0;
    const double ra = area(nodes_[root_].box);
    if (!(ra > 0.0)) return 0.0;
    double sum = 0.0;
    for (const Node& n : nodes_)
        if (n.height > 0) sum += area(n.box);
    return sum / ra;
}

bool DynamicTree::validate() const {
    if (root_ == kNull) return count_ == 0;
    if (nodes_[root_].parent != kNull) return false;
    size_t leaves = 0;
    std::vector<i32> st{root_};
    while (!st.empty()) {
        const i32 i = st.back();
        st.pop_back();
        const Node& n = nodes_[i];
        if (n.c1 == kNull) {
            if (n.c2 != kNull || n.height != 0) return false;
            ++leaves;
            continue;
        }
        const Node& a = nodes_[n.c1];
        const Node& b = nodes_[n.c2];
        if (a.parent != i || b.parent != i) return false;
        if (n.height != 1 + std::max(a.height, b.height)) return false;
        if (!encloses(n.box, a.box) || !encloses(n.box, b.box)) return false;
        st.push_back(n.c1);
        st.push_back(n.c2);
    }
    return leaves == count_;
}

}  // namespace fc
