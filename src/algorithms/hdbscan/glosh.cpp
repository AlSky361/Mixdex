/// @file glosh.cpp

// Method references: docs/references.md#density-clustering
#include "mixdex/algorithms/hdbscan/glosh.hpp"

#include <algorithm>

#include "cond_tree_internal.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/exceptions.hpp"

using namespace mixdex::constants;

namespace mixdex {

std::vector<double> compute_glosh(const std::vector<double>&,
                                  const std::vector<CondRow>& rows,
                                  const std::vector<int>& cl_parent,
                                  int n,
                                  int next_cl) {
    const int n_cl = detail::checked_condensed_rows(rows, n, next_cl);
    if (cl_parent.size() != static_cast<std::size_t>(n_cl))
    {
        mixdex::detail::fail<std::invalid_argument>(
            "parent offsets must match the condensed-tree cluster count");
    }

    std::vector<double> cl_lambda_max(n_cl, 0.0);

    for (const auto& r : rows)
    {
        int ci = r.parent_cl - n;
        cl_lambda_max[ci] = std::max(cl_lambda_max[ci], r.lambda);
    }

    for (int ci = n_cl - 1; ci >= 0; --ci)
    {
        int pai = cl_parent[ci];
        if (pai < -1 || pai >= ci)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "parent offset must precede its cluster or equal -1");
        }
        if (pai >= 0)
        {
            cl_lambda_max[pai] = std::max(cl_lambda_max[pai], cl_lambda_max[ci]);
        }
    }

    std::vector<double> scores(n, 1.0);

    // Repeated point rows are processed in input order.
    for (const CondRow& r : rows)
    {
        if (r.child_cl >= n)
        {
            continue;
        }
        int pt = r.child_cl;
        int ci = r.parent_cl - n;
        double lam_x = r.lambda;
        double lam_max = cl_lambda_max[ci];
        if (lam_x == kInf)
        {
            scores[pt] = 0.0;
        }
        else
        {
            scores[pt] =
                (lam_max > kEpsZero) ? std::max(0.0, std::min(1.0, 1.0 - lam_x / lam_max)) : 1.0;
        }
    }

    return scores;
}

}  // namespace mixdex
