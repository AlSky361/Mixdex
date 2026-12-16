/// @file graph.cpp

#include "mixdex/utils/graph.hpp"

#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "reserve_growth.hpp"

namespace mixdex {

namespace {

template <typename Discover>
void visit_component(int start,
                     const std::vector<std::vector<int>>& adjacency,
                     std::span<const Edge> edges,
                     std::span<const char> removed,
                     Discover discover) {
    std::vector<int> stack{start};
    while (!stack.empty())
    {
        const int node = stack.back();
        stack.pop_back();
        for (int id : adjacency[node])
        {
            if (removed[id])
            {
                continue;
            }

            const Edge& edge = edges[id];
            const int next = edge.u == node ? edge.v : edge.u;
            if (discover(next))
            {
                stack.push_back(next);
            }
        }
    }
}

}  // namespace

Graph::Graph(int n, int expected_degree) : n_(n) {
    if (n < 0 || expected_degree < 0)
    {
        mixdex::detail::fail<std::invalid_argument>("graph sizes must be nonnegative");
    }
    const auto size = static_cast<std::size_t>(n);
    const auto degree = static_cast<std::size_t>(expected_degree);
    if (size != 0 && degree > edges_.max_size() / size)
    {
        mixdex::detail::fail<std::length_error>("graph reserve exceeds the container limit");
    }
    adj_.resize(size);
    edges_.reserve(size * degree);
    removed_.reserve(edges_.capacity());
    for (Idx i = 0; i < n; ++i)
    {
        adj_[i].reserve(expected_degree);
    }
}

Graph::Graph(Graph&& other) noexcept {
    swap_storage(other);
}

Graph& Graph::operator=(const Graph& other) {
    Graph copy(other);
    swap_storage(copy);
    return *this;
}

Graph& Graph::operator=(Graph&& other) noexcept {
    Graph moved(std::move(other));
    swap_storage(moved);
    return *this;
}

void Graph::swap_storage(Graph& other) noexcept {
    std::swap(n_, other.n_);
    edges_.swap(other.edges_);
    removed_.swap(other.removed_);
    adj_.swap(other.adj_);
}

int Graph::n() const noexcept {
    return n_;
}

void Graph::add_edge(int u, int v, double w) {
    check_vertex(u);
    check_vertex(v);
    const auto size = edges_.size() + 1;
    const auto id =
        detail::checked_index_size(size, "graph edge count exceeds the index range") - 1;

    // Reserve every buffer before publishing the edge ID.
    detail::reserve_growth(edges_, size);
    detail::reserve_growth(removed_, removed_.size() + 1);
    detail::reserve_growth(adj_[u], adj_[u].size() + (u == v ? 2 : 1));
    if (u != v)
    {
        detail::reserve_growth(adj_[v], adj_[v].size() + 1);
    }

    edges_.emplace_back(u, v, w);
    removed_.push_back(0);
    adj_[u].push_back(id);
    adj_[v].push_back(id);
}

void Graph::remove_edge(int u, int v) {
    check_vertex(u);
    check_vertex(v);
    for (int id : adj_[u])
    {
        const Edge& e = edges_[id];
        if (!removed_[id] && (e.u == u ? e.v : e.u) == v)
        {
            removed_[id] = 1;
            return;
        }
    }
}

bool Graph::is_connected() const {
    if (n_ == 0)
    {
        return true;
    }

    std::vector<char> visited(n_, 0);
    visited[0] = 1;
    int count = 1;
    visit_component(0, adj_, edges_, removed_, [&](int next) {
        if (visited[next])
        {
            return false;
        }
        visited[next] = 1;
        ++count;
        return true;
    });

    return count == n_;
}

std::vector<int> Graph::compute_components() const {
    std::vector<int> components(n_, -1);
    int cid = 0;

    for (Idx i = 0; i < n_; ++i)
    {
        if (components[i] != -1)
        {
            continue;
        }

        components[i] = cid;
        visit_component(i, adj_, edges_, removed_, [&](int next) {
            if (components[next] != -1)
            {
                return false;
            }
            components[next] = cid;
            return true;
        });
        ++cid;
    }
    return components;
}

std::vector<int> Graph::compute_components_subset(const std::vector<int>& subset) const {
    std::unordered_map<int, int> components;
    components.reserve(subset.size());

    std::unordered_set<int> in_subset(subset.begin(), subset.end());

    int cid = 0;
    for (int start : subset)
    {
        check_vertex(start);
        if (components.count(start))
        {
            continue;
        }

        components[start] = cid;
        visit_component(start, adj_, edges_, removed_, [&](int next) {
            return in_subset.contains(next) && components.try_emplace(next, cid).second;
        });
        ++cid;
    }

    std::vector<int> result;
    result.reserve(subset.size());
    for (int v : subset)
    {
        result.push_back(components[v]);
    }
    return result;
}

const std::vector<Edge>& Graph::get_edges() const noexcept {
    return edges_;
}

const std::vector<int>& Graph::incident_edges(int u) const {
    check_vertex(u);
    return adj_[u];
}

void Graph::check_vertex(int u) const {
    if (u < 0 || u >= n_)
    {
        mixdex::detail::fail<std::invalid_argument>("graph vertex out of range");
    }
}

}  // namespace mixdex
