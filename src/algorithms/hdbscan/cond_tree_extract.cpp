/// @file cond_tree_extract.cpp

// Excess-of-mass (EOM) cluster selection; construction lives in cond_tree.cpp.
#include <algorithm>
#include <vector>

#include "cond_tree_internal.hpp"
#include "mixdex/algorithms/hdbscan/cond_tree.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/exceptions.hpp"

namespace mixdex {
namespace {

// Cluster indices are id - n; the root index is zero.
struct ClusterTree {
    std::vector<int> parent;
    std::vector<std::vector<int>> children;
};

// Stability sums lifetime contributions, including size-weighted child departures.
std::vector<double> compute_stability(const std::vector<CondRow>& rows,
                                      const std::vector<double>& lambda_birth,
                                      int n,
                                      int n_cl) {
    std::vector<double> stability(n_cl, 0.0);

    for (const auto& r : rows)
    {
        if (r.child_cl >= n)
        {
            continue;
        }
        const int ci = r.parent_cl - n;
        stability[ci] += (r.lambda - lambda_birth[ci]);
    }

    for (const auto& r : rows)
    {
        if (r.child_cl < n)
        {
            continue;
        }
        const int parent = r.parent_cl - n;
        stability[parent] += (r.lambda - lambda_birth[parent]) * r.child_cl_size;
    }
    return stability;
}

ClusterTree build_cluster_tree(const std::vector<CondRow>& rows, int n, int n_cl) {
    ClusterTree tree{std::vector<int>(n_cl, -1), std::vector<std::vector<int>>(n_cl)};
    for (const auto& r : rows)
    {
        if (r.child_cl < n)
        {
            continue;
        }
        const int chi = r.child_cl - n;
        const int pai = r.parent_cl - n;
        if (tree.parent[chi] >= 0)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "condensed-tree cluster must have one birth");
        }
        tree.parent[chi] = pai;
        tree.children[pai].push_back(chi);
    }
    return tree;
}

std::vector<int> cluster_postorder(const ClusterTree& tree) {
    std::vector<int> order;
    std::vector<int> stack = {0};
    while (!stack.empty())
    {
        const int ci = stack.back();
        stack.pop_back();
        order.push_back(ci);
        for (int ch : tree.children[ci])
        {
            stack.push_back(ch);
        }
    }
    std::reverse(order.begin(), order.end());
    return order;
}

void clear_descendant_selection(const ClusterTree& tree, int root, std::vector<bool>& selected) {
    std::vector<int> descendants = tree.children[root];
    while (!descendants.empty())
    {
        const int node = descendants.back();
        descendants.pop_back();
        selected[node] = false;
        for (int child : tree.children[node])
        {
            descendants.push_back(child);
        }
    }
}

// Bottom-up EOM compares parent stability with the selected child subtrees.
// Ties keep the parent; the root is excluded.
std::vector<bool> select_clusters_eom(const std::vector<double>& stability,
                                      const ClusterTree& tree) {
    const int n_cl = static_cast<int>(stability.size());
    std::vector<bool> selected(n_cl, false);
    std::vector<double> eff_stab(stability);

    const auto order = cluster_postorder(tree);
    eff_stab[0] = 0.0;
    for (int ci : order)
    {
        if (ci == 0)
        {
            continue;
        }
        double child_sum = 0.0;
        for (int ch : tree.children[ci])
        {
            child_sum += eff_stab[ch];
        }

        if (stability[ci] >= child_sum)
        {
            selected[ci] = true;
            eff_stab[ci] = stability[ci];

            clear_descendant_selection(tree, ci, selected);
        }
        else
        {
            eff_stab[ci] = child_sum;
        }
    }
    return selected;
}

// Use the nearest selected ancestor; otherwise mark the point as noise.
std::vector<int> label_points(const std::vector<int>& final_cluster,
                              int n,
                              const std::vector<bool>& selected,
                              const std::vector<int>& cl_parent) {
    const int n_cl = static_cast<int>(selected.size());
    std::vector<int> labels(n, constants::kNoiseLabel);

    std::vector<int> resolved_cache(n_cl, -2);
    std::vector<int> path;
    for (int p = 0; p < n; ++p)
    {
        int cl = final_cluster[p] - n;
        path.clear();
        int result = -1;
        while (cl >= 0)
        {
            if (selected[cl])
            {
                result = cl;
                break;
            }
            if (resolved_cache[cl] != -2)
            {
                result = resolved_cache[cl];
                break;
            }
            path.push_back(cl);
            cl = cl_parent[cl];
        }
        for (int c : path)
        {
            resolved_cache[c] = result;
        }

        labels[p] = result;
    }
    return labels;
}

// Assign labels by first point occurrence and emit one stability per label.
void assign_canonical_labels(std::vector<int>& labels,
                             const std::vector<double>& stability,
                             std::vector<double>& out_stabilities) {
    std::vector<int> remap(stability.size(), constants::kNoiseLabel);
    out_stabilities.clear();
    for (int& label : labels)
    {
        if (label == constants::kNoiseLabel)
        {
            continue;
        }
        int& canonical = remap[label];
        if (canonical == constants::kNoiseLabel)
        {
            canonical = static_cast<int>(out_stabilities.size());
            out_stabilities.push_back(stability[label]);
        }
        label = canonical;
    }
}

}  // namespace

void extract_clusters(const std::vector<CondRow>& rows,
                      const std::vector<double>& lambda_birth,
                      int n,
                      int next_cl,
                      const std::vector<int>& final_cluster,
                      std::vector<int>& out_labels,
                      std::vector<double>& out_stabilities) {
    const int n_cl = detail::checked_condensed_rows(rows, n, next_cl);
    if (n_cl == 0)
    {
        mixdex::detail::fail<std::invalid_argument>("condensed-tree size must include a root");
    }
    if (lambda_birth.size() != static_cast<std::size_t>(n_cl))
    {
        mixdex::detail::fail<std::invalid_argument>(
            "birth levels must match the condensed-tree cluster count");
    }
    if (final_cluster.size() != static_cast<std::size_t>(n))
    {
        mixdex::detail::fail<std::invalid_argument>(
            "final clusters must match the condensed-tree point count");
    }
    for (int id : final_cluster)
    {
        if (id != constants::kNoiseLabel && (id < n || id >= next_cl))
        {
            mixdex::detail::fail<std::invalid_argument>("final cluster ID out of range");
        }
    }

    const std::vector<double> stability = compute_stability(rows, lambda_birth, n, n_cl);
    const ClusterTree tree = build_cluster_tree(rows, n, n_cl);
    const std::vector<bool> selected = select_clusters_eom(stability, tree);

    out_labels = label_points(final_cluster, n, selected, tree.parent);
    assign_canonical_labels(out_labels, stability, out_stabilities);
}

}  // namespace mixdex
