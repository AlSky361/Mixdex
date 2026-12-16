/// @file test_hdbscan_determinism.cpp

// Check full HDBSCAN determinism across thread counts on tie-heavy data.
//
// Cover the pipeline after MST construction, including extraction and GLOSH.
// Continuous fixtures retain the regression for repeated point departures.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "mixdex/algorithms/hdbscan/hdbscan.hpp"
#include "mixdex/synthetic/synthetic.hpp"
#include "mixdex/types.hpp"
#include "mixdex/utils/constants.hpp"
#include "test_check.hpp"
#include "test_threads.hpp"

using namespace mixdex;

namespace {

// Unique lattice rows with low-cardinality categories create many distance ties.
Dataset lattice_mixed(int g) {
    std::vector<double> num;
    std::vector<int> cat;
    std::size_t n = 0;
    for (int x = 0; x < g; ++x)
    {
        for (int y = 0; y < g; ++y)
        {
            num.push_back(static_cast<double>(x));
            num.push_back(static_cast<double>(y));
            cat.push_back((x + y) % 3);
            ++n;
        }
    }
    std::vector<FeatureType> ft = {
        FeatureType::Numeric, FeatureType::Numeric, FeatureType::Categorical
    };
    std::vector<NumericType> nt = {NumericType::Continuous, NumericType::Continuous};
    return Dataset(
        std::move(num), std::move(cat), n, 2, 1, std::move(ft), std::move(nt), {"x", "y", "c"});
}

// Unique random lattices expose different tied MSTs when determinism is disabled.
// Use 1D/3D inputs to exercise canonical cluster labels.
Dataset random_lattice(std::uint64_t seed, std::size_t n, std::size_t dn, std::size_t dc) {
    std::mt19937_64 rng(seed);
    const std::size_t d = dn + dc;
    const int card = static_cast<int>(
        std::ceil(std::pow(1.5 * static_cast<double>(n), 1.0 / static_cast<double>(d))));
    std::set<std::vector<int>> seen;
    std::vector<double> num;
    std::vector<int> cat;
    while (seen.size() < n)
    {
        std::vector<int> row(d);
        for (int& v : row)
        {
            v = static_cast<int>(rng() % static_cast<std::uint64_t>(card));
        }
        if (seen.insert(row).second)
        {
            for (std::size_t k = 0; k < dn; ++k)
            {
                num.push_back(row[k]);
            }
            for (std::size_t k = 0; k < dc; ++k)
            {
                cat.push_back(row[dn + k]);
            }
        }
    }
    std::vector<FeatureType> ft;
    std::vector<NumericType> nt;
    std::vector<std::string> names;
    for (std::size_t k = 0; k < dn; ++k)
    {
        ft.push_back(FeatureType::Numeric);
        nt.push_back(NumericType::Continuous);
        names.push_back("n" + std::to_string(k));
    }
    for (std::size_t k = 0; k < dc; ++k)
    {
        ft.push_back(FeatureType::Categorical);
        names.push_back("c" + std::to_string(k));
    }
    return Dataset(
        std::move(num), std::move(cat), n, dn, dc, std::move(ft), std::move(nt), std::move(names));
}

Dataset synthetic_continuous(std::uint64_t seed) {
    SyntheticParams p;
    p.n = 300;
    p.d_num = 3;
    p.n_clusters = 3;
    p.separation = 3.0;
    p.cardinality = 4;
    p.seed = seed;
    return make_synthetic(p).dataset;
}

// Labels and GLOSH match exactly; stability sums allow floating-point rounding differences.
bool same_up_to_rounding(const HDBSCANResult& a, const HDBSCANResult& b) {
    if (a.labels != b.labels || a.outlier_scores != b.outlier_scores)
    {
        return false;
    }
    if (a.cluster_stabilities.size() != b.cluster_stabilities.size())
    {
        return false;
    }
    for (std::size_t i = 0; i < a.cluster_stabilities.size(); ++i)
    {
        const double x = a.cluster_stabilities[i], y = b.cluster_stabilities[i];
        if (!mixdex::test::close(x, y, 0.0, 1e-12))
        {
            return false;
        }
    }
    return true;
}

std::string canonical(const HDBSCANResult& r) {
    std::ostringstream os;
    os.precision(17);
    for (int lbl : r.labels)
    {
        os << lbl << ' ';
    }
    os << '|';
    for (double s : r.cluster_stabilities)
    {
        os << s << ' ';
    }
    os << '|';
    for (double s : r.outlier_scores)
    {
        os << s << ' ';
    }
    return os.str();
}

struct NamedDataset {
    const char* name;
    Dataset ds;
    int min_cluster_size;
};

struct Mode {
    const char* name;
    HDBSCANMode mode;
    int k_opt;
};

HDBSCANResult run_result(const NamedDataset& d, const Mode& m, int threads, bool det_mst) {
    mixdex::test::set_threads(threads);
    // Approximate k_opt must not exceed sqrt(n).
    const int k_opt =
        (m.k_opt == constants::kKUnset)
            ? m.k_opt
            : std::min(m.k_opt, static_cast<int>(std::sqrt(static_cast<double>(d.ds.n_rows()))));
    return hdbscan(d.ds,
                   /*m_pts=*/5,
                   d.min_cluster_size,
                   m.mode,
                   SearchMethod::BallTree,
                   constants::kDefaultLeafSize,
                   k_opt,
                   det_mst);
}

void check_repeated_runs(const NamedDataset& data,
                         const Mode& mode,
                         const HDBSCANResult& reference,
                         bool deterministic,
                         std::initializer_list<int> thread_counts) {
    constexpr int kRepetitions = 6;
    const auto expected = canonical(reference);
    MIXDEX_CHECK(!expected.empty());
    for (int threads : thread_counts)
    {
        for (int rep = 0; rep < kRepetitions; ++rep)
        {
            const auto result = run_result(data, mode, threads, deterministic);
            // Tied MSTs can change the order of stability sums.
            const bool matches = deterministic ? canonical(result) == expected
                                               : same_up_to_rounding(reference, result);
            if (!matches)
            {
                std::fprintf(stderr,
                             "hdbscan(%s, %s, mcs=%d, deterministic_mst=%d) at T=%d, rep=%d\n"
                             "reference labels|stabilities|scores:\n%s\ngot:\n%s\n",
                             data.name,
                             mode.name,
                             data.min_cluster_size,
                             deterministic,
                             threads,
                             rep,
                             expected.c_str(),
                             canonical(result).c_str());
                MIXDEX_CHECK(matches);
            }
        }
    }
}

void check_determinism(const NamedDataset& data, const Mode& mode) {
    const auto reference = run_result(data, mode, 1, true);
    check_repeated_runs(data, mode, reference, true, {2, 4, 8, 16});
    check_repeated_runs(data, mode, reference, false, {1, 4, 16});
}

std::vector<NamedDataset> make_datasets() {
    std::vector<NamedDataset> datasets;
    // Tie-heavy lattice with no repeated point departures.
    datasets.push_back({"lattice", lattice_mixed(14), 5});
    // Continuous fixtures retain the repeated-departure GLOSH regression.
    // Also exercise 1D lines, a 3D lattice and a categorical lattice.
    datasets.push_back({"line_1d", random_lattice(21, 90, 1, 0), 5});
    datasets.push_back({"line_1d", random_lattice(22, 260, 1, 0), 5});
    datasets.push_back({"lattice_3d", random_lattice(23, 390, 3, 0), 5});
    datasets.push_back({"lattice_2n1c", random_lattice(24, 250, 2, 1), 5});
    for (std::uint64_t seed : {1, 2, 3})
    {
        datasets.push_back({"synthetic", synthetic_continuous(seed), 5});
        datasets.push_back({"synthetic", synthetic_continuous(seed), 10});
    }
    return datasets;
}

void check_all_modes() {
    const auto datasets = make_datasets();
    // Approximate requires connected kNN graphs with k_opt in [m_pts, sqrt(n)].
    const Mode modes[] = {
        {"Exact", HDBSCANMode::Exact, constants::kKUnset},
        {"Approximate", HDBSCANMode::Approximate, 12},
        // Automatic mutual-reachability k selection must also be deterministic.
        {"ApproximateAuto", HDBSCANMode::Approximate, constants::kKUnset}
    };

    for (const NamedDataset& d : datasets)
    {
        for (const Mode& m : modes)
        {
            check_determinism(d, m);
        }
    }
}

}  // namespace

int main() {
    check_all_modes();
    return 0;
}
