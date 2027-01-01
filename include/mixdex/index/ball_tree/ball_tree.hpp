/// @file ball_tree.hpp
/// @brief Declares the BallTree search index for mixed data.

#pragma once
#include <functional>
#include <span>
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/index/ball_tree/node_categories.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/fm_heap.hpp"
#include "mixdex/utils/omp_macros.hpp"

namespace mixdex {

/// @brief Indexes mixed data for nearest-neighbor and radius searches.
/// @details The Dataset must outlive the tree. Rebuild the tree after changing the dataset.
/// Stored-row searches exclude the query row. External rows must match the indexed schema,
/// encoding, and scaling, and are supported in composite-distance mode.
/// Search results with distances are sorted by distance, then by row index.
/// The radius_ids method returns row positions in traversal order.
/// @pre Indexed queries require a valid dataset row. Bounds require valid node indices.
/// @see docs/distance-bounds.md
class BallTree : public MutualReachabilitySearch {
public:
    /// @brief Row range and summaries for a subtree.
    struct Node {
        Idx center_idx{kInvalidIdx};  ///< Row index in the dataset.

        /// @brief Maximum numeric distance to the center, normalized by total feature weight.
        double radius_num{0.0};

        Idx left{kInvalidIdx};   ///< Node ID for the first subrange, or kInvalidIdx.
        Idx right{kInvalidIdx};  ///< Node ID for the second subrange, or kInvalidIdx.
        Idx low{0};              ///< Start of the subtree's range in indices().
        Idx high{0};             ///< One past the end of that range.

        NodeCatPresent cat_present;  ///< Category presence by feature.

        /// @return Whether this node has no children.
        bool is_leaf() const noexcept {
            return left == kInvalidIdx && right == kInvalidIdx;
        }
    };

    /// @brief Additional summaries for mutual-reachability bounds.
    struct MReachNode {
        double radius{0.0};    ///< Maximum mutual reachability distance to the center.
        double min_core{0.0};  ///< Minimum core distance among the rows in the node.
    };

    /// SearchOnly omits centers, radii and set-code lists. Scalar codes and size ranges remain.
    enum class Summaries {
        Full,
        SearchOnly
    };

    /// @brief Builds an index that borrows the dataset.
    /// @param data Dataset that outlives the tree.
    /// @param leaf_size Positive leaf capacity.
    /// @param summaries Full preserves diagnostic node data. SearchOnly keeps pruning data.
    /// @throws std::invalid_argument If leaf_size is not positive or the policy is unknown.
    explicit BallTree(const Dataset& data, int leaf_size, Summaries summaries = Summaries::Full);

    BallTree(const Dataset&&, int, Summaries = Summaries::Full) = delete;

    /// @return Whether node centers, radii and set-code lists were requested.
    bool has_diagnostics() const noexcept {
        return summaries_ == Summaries::Full;
    }

    /// @brief Copies the tree.
    /// @param other Source tree.
    BallTree(const BallTree& other) = default;

    /// @brief Transfers the index and leaves the source tree empty with its dataset binding intact.
    /// @param other Source tree.
    BallTree(BallTree&& other) noexcept;

    BallTree& operator=(const BallTree&) = delete;
    BallTree& operator=(BallTree&&) = delete;

    std::vector<std::pair<int, double>> knn_filtered(
        const RowView& q,
        int k,
        std::span<const unsigned char> active,
        std::span<const int> excluded = {}) const override;

    std::vector<std::pair<int, double>> knn(Idx query_idx, int k) const override;

    std::vector<std::pair<int, double>> radius_query(Idx query_idx, double r) const override;

    std::vector<std::pair<int, double>> knn(const RowView& q, int k) const override;

    std::vector<std::pair<int, double>> radius_query(const RowView& q, double r) const override;

    bool has_neighbours_within(Idx query_idx, double r, int at_least) const override;

    void radius_ids(Idx query_idx, double r, std::vector<int>& out) const override;

    double kth_distance(Idx query_idx, int k) const override;

    double kth_distance(const RowView& q, int k) const override;

    const Dataset& dataset() const noexcept override {
        return data_;
    }

    /// @brief Checks that external queries are available.
    /// @throws std::invalid_argument If mutual reachability is active.
    void check_external_ready() const override {
        require_composite_query(core_dist() != nullptr);
    }

    int n_rows() const noexcept override {
        return static_cast<int>(indices_.size());
    }

    /// @brief Copies core distances, prepares node summaries, and activates mutual reachability.
    /// @param cd One finite, nonnegative core distance per indexed row.
    /// @pre No concurrent access to this tree while updating core distances.
    /// @throws std::invalid_argument If the count or any core distance is invalid.
    void set_core_dist(const std::vector<double>& cd) override;

    /// @return Borrowed core distances in row order, or nullptr in composite-distance mode.
    const std::vector<double>* core_dist() const noexcept {
        return metric_type_ == MetricType::MReach ? &core_copy_ : nullptr;
    }

    /// @brief Computes the composite-distance bound from an indexed row to a node.
    /// @param query_idx Index of the query row in the dataset.
    /// @param node_idx Index in nodes().
    /// @return A lower bound on the distance from the query to any row in the node.
    double lower_bound(Idx query_idx, Idx node_idx) const;

    /// @brief Computes the composite-distance bound from an external row to a node.
    /// @param q External row in the dataset's feature space.
    /// @param node_idx Index in nodes().
    /// @return A lower bound on the distance from the query to any row in the node.
    double lower_bound_row(const RowView& q, Idx node_idx) const;

    /// @brief Computes the mutual reachability bound from an indexed row to a node.
    /// @param query_idx Index of the query row in the dataset.
    /// @param node_idx Index in nodes().
    /// @pre Mutual reachability is active.
    /// @return A lower bound on mutual reachability from the query to any row in the node.
    double lower_bound_mreach(Idx query_idx, Idx node_idx) const;

    /// @brief Computes the mutual reachability bound between two nodes.
    /// @param qnode_idx,rnode_idx Indices in nodes().
    /// @pre Mutual reachability is active.
    /// @return A lower bound on mutual reachability between any two rows from the respective nodes.
    double lower_bound_mreach_node(Idx qnode_idx, Idx rnode_idx) const;

    /// @brief Evaluates the active distance between two indexed rows.
    /// @param i,j Dataset row indices.
    /// @return Composite or mutual-reachability distance, according to the active mode.
    double call_metric(Idx i, Idx j) const;

    /// @return The borrowed node array. SearchOnly uses kInvalidIdx for centers and zero
    /// for omitted radii. Its set-code lists are empty even for nonempty sets.
    const std::vector<Node>& nodes() const noexcept {
        return nodes_;
    }

    /// @return Borrowed mutual-reachability summaries in node order when active.
    const std::vector<MReachNode>& mreach_nodes() const noexcept {
        return mreach_nodes_;
    }

    /// @return The borrowed permutation of dataset row indices in tree order.
    const std::vector<int>& indices() const noexcept {
        return indices_;
    }

    /// @return The root index in nodes(), or kInvalidIdx for an empty tree.
    int root() const noexcept {
        return root_;
    }

    /// @brief Views the minimum value of each numeric feature in the node.
    /// @param node_idx Index in nodes().
    /// @return A borrowed view in numeric feature order.
    std::span<const double> bbox_lo(Idx node_idx) const noexcept {
        const std::size_t n_num = static_cast<std::size_t>(data_.n_num());
        return {bbox_lo_flat_.data() + static_cast<std::size_t>(node_idx) * n_num, n_num};
    }

    /// @brief Views the maximum value of each numeric feature in the node.
    /// @param node_idx Index in nodes().
    /// @return A borrowed view in numeric feature order.
    std::span<const double> bbox_hi(Idx node_idx) const noexcept {
        const std::size_t n_num = static_cast<std::size_t>(data_.n_num());
        return {bbox_hi_flat_.data() + static_cast<std::size_t>(node_idx) * n_num, n_num};
    }

private:
    const Dataset& data_;
    int leaf_size_;
    Summaries summaries_;
    MetricType metric_type_{MetricType::Composite};
    std::vector<int> indices_;
    std::vector<Node> nodes_;
    std::vector<MReachNode> mreach_nodes_;

    // Numeric bounds are stored in consecutive blocks of data_.n_num() values per node.
    std::vector<double> bbox_lo_flat_;
    std::vector<double> bbox_hi_flat_;

    Idx root_{kInvalidIdx};
    std::vector<double> core_copy_;

    // Borrowed by categorical column. Scalar columns have no dictionary.
    using SetDictionary = std::vector<std::vector<Code>>;
    std::vector<const SetDictionary*> set_dictionaries_;

    double distance_lb(const RowView& q, Idx node_idx, double* order = nullptr) const;

    int build(Idx low, Idx high, std::vector<int>& scratch);

    struct SearchBounds {
        double order;
        double prune;
    };

    SearchBounds knn_bounds(const RowView& q, Idx query_idx, Idx node_idx) const;

    double lb_node(const RowView& q, Idx query_idx, Idx node_idx) const;

    double dist_to(const RowView& q, Idx query_idx, Idx j, double bound) const;
    void knn_search(Idx node_idx, const RowView& q, Idx query_idx, FixedMaxHeap& heap) const;
    void radius_search(Idx node_idx,
                       const RowView& q,
                       Idx query_idx,
                       double r,
                       std::vector<std::pair<int, double>>& result) const;

    template <class Sink>
    void radius_traverse(
        Idx node_idx, const RowView& q, Idx query_idx, double r, Sink&& sink) const;
};

}  // namespace mixdex

#include "mixdex/index/ball_tree/ball_tree.ipp"
