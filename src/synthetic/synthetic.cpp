/// @file synthetic.cpp

#include "mixdex/synthetic/synthetic.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/exceptions.hpp"

namespace mixdex {

namespace {

constexpr int kLastOddPower = 23;
constexpr int kDiscardBits = std::mt19937_64::word_size - std::numeric_limits<double>::digits;
constexpr double kSignedUnitStep = 0x1p-52;

// DLMF 4.6.4. Range reduction keeps |z| below 0.172.
double polar_log(double x) {
    int exponent;
    double m = std::frexp(x, &exponent);
    if (m < std::numbers::sqrt2 / 2.0)
    {
        m *= 2.0;
        --exponent;
    }
    const double z = (m - 1.0) / (m + 1.0);
    const double square = z * z;
    double sum = 0.0;
    for (int power = kLastOddPower; power > 0; power -= 2)
    {
        sum = 1.0 / power + square * sum;
    }
    return exponent * std::numbers::ln2 + 2.0 * z * sum;
}

// Marsaglia–Bray polar method with a fixed engine-to-double mapping.
class Gaussian {
public:
    double operator()(std::mt19937_64& rng) {
        if (has_spare_)
        {
            has_spare_ = false;
            return spare_;
        }
        for (;;)
        {
            const double x = coordinate(rng);
            const double y = coordinate(rng);
            const double radius = x * x + y * y;
            if (radius < 1.0)
            {
                const double factor = std::sqrt(-2.0 * polar_log(radius) / radius);
                spare_ = y * factor;
                has_spare_ = true;
                return x * factor;
            }
        }
    }

private:
    static double coordinate(std::mt19937_64& rng) {
        // Midpoints exclude zero, so the polar radius is strictly positive.
        return (static_cast<double>(rng() >> kDiscardBits) * kSignedUnitStep - 1.0) +
               kSignedUnitStep / 2.0;
    }

    bool has_spare_ = false;
    double spare_ = 0.0;
};

struct Dimensions {
    std::size_t numeric;
    std::size_t categorical;
};

struct Samples {
    std::vector<double> numeric;
    std::vector<double> latent_categories;
    std::vector<int> labels;
};

void validate_parameters(const SyntheticParams& p) {
    if (p.n == 0)
    {
        mixdex::detail::fail<std::invalid_argument>("n must be positive");
    }
    detail::checked_index_size(p.n, "synthetic row count exceeds the index range");
    detail::checked_index_size(p.d_num, "synthetic feature count exceeds the index range");
    if (p.d_num == 0 && p.p_cat <= 0.0)
    {
        mixdex::detail::fail<std::invalid_argument>(
            "dataset must have at least one feature (numeric or categorical)");
    }
    if (!std::isfinite(p.p_cat) || p.p_cat < 0.0 || p.p_cat > 1.0)
    {
        mixdex::detail::fail<std::invalid_argument>("p_cat must be finite and in [0,1]");
    }
    if (p.n_clusters <= 0 || static_cast<std::size_t>(p.n_clusters) > p.n)
    {
        mixdex::detail::fail<std::invalid_argument>("n_clusters must be in [1, n]");
    }
    if (p.cardinality < 2)
    {
        mixdex::detail::fail<std::invalid_argument>("cardinality must be >= 2");
    }
    if (!std::isfinite(p.cluster_density) || p.cluster_density < 1.0)
    {
        mixdex::detail::fail<std::invalid_argument>("cluster_density must be finite and >= 1.0");
    }
    if (!std::isfinite(p.elongation) || p.elongation < 1.0)
    {
        mixdex::detail::fail<std::invalid_argument>("elongation must be finite and >= 1.0");
    }
    if (!std::isfinite(p.cluster_std) || p.cluster_std <= 0.0)
    {
        mixdex::detail::fail<std::invalid_argument>("cluster_std must be finite and positive");
    }
    if (!std::isfinite(p.separation) || !std::isfinite(p.cat_separation))
    {
        mixdex::detail::fail<std::invalid_argument>("separation values must be finite");
    }
}

Dimensions feature_counts(const SyntheticParams& p) {
    if (p.p_cat == 0.0)
    {
        return {p.d_num, 0};
    }
    const std::size_t numeric = p.p_cat == 1.0 ? 0 : p.d_num;
    const double total = p.p_cat == 1.0 ? static_cast<double>(std::max<std::size_t>(p.d_num, 1))
                                        : static_cast<double>(p.d_num) / (1.0 - p.p_cat);
    const double categorical = std::max(1.0, std::round(total * p.p_cat));
    const auto limit = static_cast<std::size_t>(std::numeric_limits<Idx>::max());
    if (categorical > static_cast<double>(limit - numeric))
    {
        mixdex::detail::fail<std::length_error>("synthetic feature count exceeds the index range");
    }
    const auto count = static_cast<std::size_t>(categorical);
    if (numeric == 0)
    {
        auto remaining = p.n - 1;
        for (std::size_t i = 0; i < count; ++i)
        {
            remaining /= static_cast<std::size_t>(p.cardinality);
        }
        if (remaining != 0)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "n exceeds the number of distinct categorical rows");
        }
    }
    return {numeric, count};
}

std::vector<std::size_t> cluster_sizes(std::size_t n, int n_clusters, double cluster_density) {
    std::vector<std::size_t> sizes(static_cast<std::size_t>(n_clusters));

    if (cluster_density <= 1.0 || n_clusters == 1)
    {
        std::size_t base = n / static_cast<std::size_t>(n_clusters);
        std::fill(sizes.begin(), sizes.end(), base);
        sizes.back() += n - base * static_cast<std::size_t>(n_clusters);
        return sizes;
    }

    const auto requested = static_cast<std::size_t>(static_cast<double>(n) / cluster_density);
    const auto rest_count = static_cast<std::size_t>(n_clusters - 1);
    const auto first = std::clamp<std::size_t>(requested, 1, n - rest_count);
    const auto remaining = n - first;
    std::size_t base = remaining / rest_count;

    sizes[0] = first;
    for (std::size_t i = 1; i < sizes.size(); ++i)
    {
        sizes[i] = base;
    }
    sizes.back() += remaining - base * rest_count;
    return sizes;
}

std::vector<std::vector<double>> cluster_centers(int n_clusters,
                                                 std::size_t d_num,
                                                 double separation,
                                                 double cluster_std) {
    std::vector<std::vector<double>> centers(static_cast<std::size_t>(n_clusters),
                                             std::vector<double>(d_num, 0.0));
    for (int k = 0; k < n_clusters; ++k)
    {
        const auto axis = static_cast<std::size_t>(k) % d_num;
        centers[static_cast<std::size_t>(k)][axis] =
            static_cast<double>(k) * separation * cluster_std;
    }
    return centers;
}

double checked_sample(double value) {
    if (!std::isfinite(value))
    {
        mixdex::detail::fail<std::overflow_error>("synthetic sample is not finite");
    }
    return value;
}

void append_numeric_sample(std::span<const double> center,
                           std::size_t d_num,
                           const SyntheticParams& params,
                           std::mt19937_64& rng,
                           Gaussian& gaussian,
                           std::vector<double>& numeric) {
    for (std::size_t axis = 0; axis < center.size(); ++axis)
    {
        const double sigma =
            axis == 0 ? params.cluster_std * params.elongation : params.cluster_std;
        const double value = center[axis] + gaussian(rng) * sigma;
        // The latent draw also advances the random stream for categorical-only data.
        if (axis < d_num)
        {
            numeric.push_back(checked_sample(value));
        }
    }
}

Samples sample_clusters(const SyntheticParams& p, Dimensions dimensions) {
    const double cat_separation = p.cat_separation < 0.0 ? p.separation : p.cat_separation;
    const auto center_axes = std::max<std::size_t>(p.d_num, 1);
    const auto sizes = cluster_sizes(p.n, p.n_clusters, p.cluster_density);
    const auto centers = cluster_centers(p.n_clusters, center_axes, p.separation, p.cluster_std);
    std::mt19937_64 rng(p.seed);
    Gaussian gauss;

    Samples samples;
    samples.numeric.reserve(detail::checked_size_product(p.n, dimensions.numeric));
    samples.latent_categories.reserve(detail::checked_size_product(p.n, dimensions.categorical));
    samples.labels.reserve(p.n);

    for (int k = 0; k < p.n_clusters; ++k)
    {
        const auto k_idx = static_cast<std::size_t>(k);
        const double latent_center = static_cast<double>(k) * cat_separation * p.cluster_std;
        for (std::size_t j = 0; j < sizes[k_idx]; ++j)
        {
            append_numeric_sample(
                centers[k_idx], dimensions.numeric, p, rng, gauss, samples.numeric);
            for (std::size_t c = 0; c < dimensions.categorical; ++c)
            {
                const double value = latent_center + gauss(rng) * p.cluster_std;
                samples.latent_categories.push_back(checked_sample(value));
            }
            samples.labels.push_back(k);
        }
    }
    return samples;
}

std::vector<int> bin_categories(const std::vector<double>& latent,
                                std::size_t rows,
                                std::size_t dimensions,
                                int cardinality) {
    std::vector<int> codes(latent.size());
    for (std::size_t c = 0; c < dimensions; ++c)
    {
        std::vector<double> column(rows);
        for (std::size_t i = 0; i < rows; ++i)
        {
            column[i] = latent[i * dimensions + c];
        }
        auto sorted = column;
        std::sort(sorted.begin(), sorted.end());

        std::vector<double> cuts(static_cast<std::size_t>(cardinality - 1));
        for (int q = 1; q < cardinality; ++q)
        {
            const double fraction = static_cast<double>(q) / static_cast<double>(cardinality);
            const auto idx = static_cast<std::size_t>(fraction * static_cast<double>(rows));
            cuts[static_cast<std::size_t>(q - 1)] = sorted[std::min(idx, rows - 1)];
        }
        for (std::size_t i = 0; i < rows; ++i)
        {
            const auto cut = std::upper_bound(cuts.begin(), cuts.end(), column[i]);
            codes[i * dimensions + c] = static_cast<int>(cut - cuts.begin());
        }
    }
    return codes;
}

Dataset make_dataset(std::vector<double> numeric,
                     std::vector<int> categories,
                     std::size_t rows,
                     Dimensions dimensions) {
    std::vector<FeatureType> feature_types(dimensions.numeric, FeatureType::Numeric);
    feature_types.insert(feature_types.end(), dimensions.categorical, FeatureType::Categorical);
    std::vector<NumericType> numeric_types(dimensions.numeric, NumericType::Continuous);
    std::vector<std::string> names;
    names.reserve(dimensions.numeric + dimensions.categorical);
    for (std::size_t i = 0; i < dimensions.numeric; ++i)
    {
        names.push_back("num_" + std::to_string(i));
    }
    for (std::size_t i = 0; i < dimensions.categorical; ++i)
    {
        names.push_back("cat_" + std::to_string(i));
    }
    return Dataset(std::move(numeric),
                   std::move(categories),
                   rows,
                   dimensions.numeric,
                   dimensions.categorical,
                   std::move(feature_types),
                   std::move(numeric_types),
                   std::move(names));
}

}  // namespace

SyntheticResult make_synthetic(const SyntheticParams& params) {
    validate_parameters(params);
    const auto dimensions = feature_counts(params);
    auto samples = sample_clusters(params, dimensions);
    auto categories = bin_categories(
        samples.latent_categories, params.n, dimensions.categorical, params.cardinality);
    return {
        make_dataset(std::move(samples.numeric), std::move(categories), params.n, dimensions),
        std::move(samples.labels)
    };
}

}  // namespace mixdex
