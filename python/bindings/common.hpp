/// @file common.hpp
/// @brief Declares shared helpers for Python bindings.

#pragma once
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <span>
#include <tuple>
#include <utility>

#include "mixdex/data/dataset.hpp"
#include "mixdex/index/index.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/aliases.hpp"

namespace py = pybind11;

namespace mixdex::pybind {

/// @param index Row position to validate.
/// @param count Number of valid row positions.
/// @throws std::invalid_argument If the position is outside [0, count).
void check_index(Idx index, int count);

// Keep pybind11 array wrappers out of the exported symbols.
#if defined(__GNUC__) || defined(__clang__)
#define MIXDEX_HIDDEN __attribute__((visibility("hidden")))
#else
#define MIXDEX_HIDDEN
#endif
/// @brief Owns the Python buffer handles for a numeric and categorical query batch.
struct MIXDEX_HIDDEN QueryBatch {
    py::array_t<double, py::array::c_style | py::array::forcecast>
        num;                                                          ///< Row-major numeric values.
    py::array_t<int, py::array::c_style | py::array::forcecast> cat;  ///< Row-major category codes.
    std::size_t m{0};  ///< Row count shared by both blocks.

    /// @return Numeric block borrowed from the Python buffer, or an empty span.
    std::span<const double> num_span() const {
        return {num.size() ? num.data() : nullptr, static_cast<std::size_t>(num.size())};
    }

    /// @return Category block borrowed from the Python buffer, or an empty span.
    std::span<const int> cat_span() const {
        return {cat.size() ? cat.data() : nullptr, static_cast<std::size_t>(cat.size())};
    }
};

/// @param data Indexed dataset defining the numeric and categorical widths.
/// @param x_num Numeric matrix; None denotes an absent numeric block.
/// @param x_cat Categorical matrix; None denotes an absent categorical block.
/// @return Contiguous buffers with the same row count and matching feature widths.
/// @throws std::invalid_argument If the schema or the row counts do not match.
QueryBatch make_query_batch(const Dataset& data, const py::object& x_num, const py::object& x_cat);

/// @brief Builds the C++ index while the GIL is released.
/// @param data Dataset that outlives the index.
/// @param method Search implementation.
/// @param leaf_size Positive leaf capacity for a tree search.
/// @return The index borrowing data.
inline Index build_index(const Dataset& data, SearchMethod method, int leaf_size) {
    py::gil_scoped_release release;
    return Index(data, method, leaf_size);
}

/// @param s Search using the same schema and scale as the queries.
/// @param x_num Numeric query matrix, or None without numeric features.
/// @param x_cat Categorical query matrix, or None without categorical features.
/// @param k Positive maximum neighbors per query.
/// @return Neighbor lists in query-row order.
inline auto knn_query_points(const NeighbourSearch& s,
                             const py::object& x_num,
                             const py::object& x_cat,
                             int k) {
    auto b = make_query_batch(s.dataset(), x_num, x_cat);
    py::gil_scoped_release release;
    return s.knn_query_batch(b.num_span(), b.cat_span(), b.m, k);
}

/// @param s Search using the same schema and scale as the queries.
/// @param x_num Numeric query matrix, or None without numeric features.
/// @param x_cat Categorical query matrix, or None without categorical features.
/// @param r Inclusive distance cutoff.
/// @return Neighbor lists in query-row order.
inline auto radius_query_points(const NeighbourSearch& s,
                                const py::object& x_num,
                                const py::object& x_cat,
                                double r) {
    auto b = make_query_batch(s.dataset(), x_num, x_cat);
    py::gil_scoped_release release;
    return s.radius_query_batch(b.num_span(), b.cat_span(), b.m, r);
}

/// @brief Registers the Dataset and Index overloads with the same handler.
/// @param m Target Python module.
/// @param name Shared Python function name.
/// @param fn Handler for a search plus query arguments; it manages the GIL.
/// @param extra Binding metadata shared by both overloads.
template <class Fn, class R, class... A, class... Extra>
void def_indexed_impl(py::module_& m,
                      const char* name,
                      Fn fn,
                      R (Fn::*)(const NeighbourSearch&, A...) const,
                      Extra... extra) {
    m.def(
        name,
        [fn](const Dataset& data, A... a, SearchMethod method, int leaf_size) {
            const Index idx = build_index(data, method, leaf_size);
            return fn(idx.search(), std::forward<A>(a)...);
        },
        py::arg("data"),
        extra...,
        py::arg("method") = SearchMethod::BallTree,
        py::arg("leaf_size") = constants::kDefaultLeafSize);
    m.def(
        name,
        [fn](const Index& idx, A... a) {
            return fn(idx.search(), std::forward<A>(a)...);
        },
        py::arg("index"),
        extra...);
}

/// @copydoc mixdex::pybind::def_indexed_impl
template <class Fn, class... Extra>
void def_indexed(py::module_& m, const char* name, Fn fn, Extra... extra) {
    def_indexed_impl(m, name, fn, &Fn::operator(), extra...);
}

// Registrations called from the Python module entry point.

/// @param m Target module for enums, features, dataset, quantiles, scaling and synthetic data.
void bind_data(py::module_& m);

/// @param m Target module for scalar and set label dictionaries.
void bind_encoding(py::module_& m);

/// @param m Target module for distances and density hierarchy.
void bind_density(py::module_& m);

/// @param m Target module for index, balltree, queries and graphs.
void bind_index(py::module_& m);

/// @param m Target module for graphs and minimum spanning trees.
void bind_mst(py::module_& m);

/// @param m Target module for dbscan, knn classification, outliers and lof.
void bind_algorithms(py::module_& m);

/// @param m Target module for condensed tree, glosh and hdbscan.
void bind_hdbscan(py::module_& m);

}  // namespace mixdex::pybind
