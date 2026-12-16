/// @file bind_hdbscan.cpp

#include "common.hpp"
#include "mixdex/algorithms/hdbscan/cond_tree.hpp"
#include "mixdex/algorithms/hdbscan/glosh.hpp"
#include "mixdex/algorithms/hdbscan/hdbscan.hpp"
#include "mixdex/data/dataset.hpp"

#ifdef MIXDEX_PROFILE_FASTPATH
#include "../../src/algorithms/hdbscan/cond_tree_internal.hpp"
#endif

namespace mixdex::pybind {
using namespace mixdex;

void bind_hdbscan(py::module_& m) {
    py::class_<CondRow>(m, "CondRow")
        .def_readonly("parent_cl", &CondRow::parent_cl)
        .def_readonly("child_cl", &CondRow::child_cl)
        .def_readonly("lambda_", &CondRow::lambda)
        .def_readonly("size", &CondRow::child_cl_size);

    m.def(
        "extract_clusters",
        [](const std::vector<CondRow>& rows,
           const std::vector<double>& lambda_birth,
           int n,
           int next_cl,
           const std::vector<int>& final_cluster) {
            std::vector<int> labels;
            std::vector<double> stabilities;
            extract_clusters(rows, lambda_birth, n, next_cl, final_cluster, labels, stabilities);
            return std::make_tuple(labels, stabilities);
        },
        py::arg("rows"),
        py::arg("lambda_birth"),
        py::arg("n"),
        py::arg("next_cl"),
        py::arg("final_cluster"));

    m.def(
        "compute_glosh",
        [](const std::vector<double>& core,
           const std::vector<CondRow>& rows,
           const std::vector<int>& cl_parent,
           int n,
           int next_cl) {
            return compute_glosh(core, rows, cl_parent, n, next_cl);
        },
        py::arg("core"),
        py::arg("rows"),
        py::arg("cl_parent"),
        py::arg("n"),
        py::arg("next_cl"));

    m.def(
        "build_condensed_tree",
        [](const std::vector<Edge>& mst, int n, int mcs, const std::vector<double>& core) {
            std::vector<CondRow> rows;
            std::vector<double> lambda_birth;
            std::vector<int> final_cluster;
            int next_cl = 0;

            build_condensed_tree(mst, n, mcs, core, rows, lambda_birth, next_cl, final_cluster);

            return std::make_tuple(rows, lambda_birth, next_cl, final_cluster);
        },
        py::arg("mst"),
        py::arg("n"),
        py::arg("min_cluster_size"),
        py::arg("core"));

    py::class_<HDBSCANResult>(m, "HDBSCANResult")
        .def_readonly("labels", &HDBSCANResult::labels)
        .def_readonly("outlier_scores", &HDBSCANResult::outlier_scores)
        .def_readonly("cluster_stabilities", &HDBSCANResult::cluster_stabilities);

    m.def(
        "hdbscan",
        [](const Dataset& data,
           int m_pts,
           int min_cluster_size,
           HDBSCANMode mode,
           SearchMethod method,
           int leaf_size,
           int k_opt,
           bool deterministic_mst) {
            py::gil_scoped_release release;  // Only C++ data is accessed while the GIL is released.
            return hdbscan(
                data, m_pts, min_cluster_size, mode, method, leaf_size, k_opt, deterministic_mst);
        },
        py::arg("data"),
        py::arg("m_pts"),
        py::arg("min_cluster_size"),
        py::arg("mode"),
        py::arg("method"),
        py::arg("leaf_size") = constants::kDefaultLeafSize,
        py::arg("k_opt") = constants::kKUnset,
        py::arg("deterministic_mst") = true);

#ifdef MIXDEX_PROFILE_FASTPATH
    m.def("_fp_stats", []() {
        const auto stats = detail::fast_path_profile(false);
        py::dict d;
        d["hot_steps"] = stats.hot_steps;
        d["multicluster"] = stats.multicluster;
        d["multinonself"] = stats.multinonself;
        d["group_gt2"] = stats.group_gt2;
        d["self_unrelated"] = stats.self_unrelated;
        d["cap_bothbig"] = stats.cap_bothbig;
        d["ok"] = stats.ok;
        const double count = static_cast<double>(stats.multinonself);
        d["multinonself_avg_edges"] =
            count > 0.0 ? static_cast<double>(stats.nonself_edges) / count : 0.0;
        d["multinonself_avg_size"] =
            count > 0.0 ? static_cast<double>(stats.cluster_sizes) / count : 0.0;
        return d;
    });
    m.def("_fp_reset", []() {
        detail::fast_path_profile(true);
    });
#endif
}

}  // namespace mixdex::pybind
