/// @file graph.hpp
/// @brief Declares the weighted graph and edge types.

#pragma once
#include <stdexcept>
#include <vector>

#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/exceptions.hpp"

namespace mixdex {

/// @brief Weighted edge with vertex indices as endpoints.
struct Edge {
    Idx u;     ///< First endpoint in insertion order.
    Idx v;     ///< Second endpoint in insertion order.
    double w;  ///< Edge weight.

    Edge() = default;

    /// @param from,to Endpoint vertex indices.
    /// @param weight Edge weight.
    Edge(Idx from, Idx to, double weight) noexcept : u(from), v(to), w(weight) {
    }
};

namespace detail {
/// @param edge Edge with endpoints in the vertex index space.
/// @param n Number of vertices.
/// @throws std::invalid_argument If either endpoint is outside the graph.
inline void check_edge_vertices(const Edge& edge, int n) {
    if (edge.u < 0 || edge.u >= n || edge.v < 0 || edge.v >= n)
    {
        mixdex::detail::fail<std::invalid_argument>("edge vertex out of range");
    }
}
}  // namespace detail

/// @param a,b Weighted edges.
/// @return Whether a has lower weight; endpoints do not break ties.
inline bool operator<(const Edge& a, const Edge& b) {
    return a.w < b.w;
}

/// Undirected weighted graph; adjacency stores IDs into the shared edge array.
class Graph {
public:
    Graph() = default;

    /// @param n Nonnegative vertex count; no edges are reserved.
    /// @throws std::invalid_argument If n is negative.
    explicit Graph(int n) : Graph(n, 0) {
    }

    /// @brief Constructs an empty graph and reserves space for future edges.
    /// @param n Nonnegative vertex count.
    /// @param expected_degree Nonnegative per-vertex reservation hint.
    /// @throws std::invalid_argument If either size is negative.
    /// @throws std::length_error If the reservation exceeds the container limit.
    Graph(int n, int expected_degree);

    /// @brief Copies the graph.
    /// @param other Source graph.
    Graph(const Graph& other) = default;

    /// @brief Transfers the graph and leaves the source empty.
    /// @param other Source graph.
    Graph(Graph&& other) noexcept;

    /// @param other Source graph.
    /// @return This graph after copying.
    Graph& operator=(const Graph& other);

    /// @brief Transfers the graph and leaves the source empty.
    /// @param other Source graph.
    /// @return This graph after the transfer.
    Graph& operator=(Graph&& other) noexcept;

    /// @return Number of vertices, including isolated vertices.
    int n() const noexcept;

    /// @brief Appends an undirected edge. Parallel edges and loops are allowed.
    /// @param u,v Vertex indices.
    /// @param w Edge weight.
    /// @throws std::invalid_argument If either vertex is out of range.
    /// @throws std::length_error If another edge would exceed the index or storage limit.
    void add_edge(Idx u, Idx v, double w);

    /// @brief Marks the first active edge between the endpoints as removed.
    /// @param u,v Vertex indices.
    /// @throws std::invalid_argument If either vertex is out of range.
    void remove_edge(Idx u, Idx v);

    /// @return Whether the active edges connect all vertices.
    bool is_connected() const;

    /// @return Borrowed edge storage with stable IDs, including removed edges.
    const std::vector<Edge>& get_edges() const noexcept;

    /// @param u Vertex index.
    /// @return Borrowed edge IDs; check edge_removed() to exclude deleted edges.
    /// @throws std::invalid_argument If the vertex is out of range.
    const std::vector<int>& incident_edges(Idx u) const;

    /// @return Component labels in vertex order, using active edges.
    std::vector<int> compute_components() const;

    /// @brief Labels components of the induced subgraph in input order.
    /// @param subset Vertex indices defining the subgraph.
    /// @return One component label per subset entry.
    /// @throws std::invalid_argument If a vertex is out of range.
    std::vector<int> compute_components_subset(const std::vector<int>& subset) const;

    /// @brief Tests whether an edge ID has been removed.
    /// @param id Index in get_edges().
    /// @return Whether the edge is logically removed.
    bool edge_removed(int id) const noexcept {
        return removed_[id] != 0;
    }

private:
    void check_vertex(Idx u) const;
    void swap_storage(Graph& other) noexcept;

    int n_{0};
    std::vector<Edge> edges_;

    // Condensed-tree deletion flags indexed by edge ID.
    std::vector<char> removed_;

    std::vector<std::vector<int>> adj_;
};

}  // namespace mixdex
