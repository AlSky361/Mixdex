/// @file dataset_rows.cpp

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "mixdex/data/dataset.hpp"
#include "mixdex/utils/exceptions.hpp"

namespace mixdex {

namespace {

// SplitMix64 increment and Stafford Mix13 parameters (docs/references.md#row-hashing).
constexpr std::uint64_t kSplitMixIncrement = 0x9e3779b97f4a7c15ULL;
constexpr std::uint64_t kMixFirstMultiplier = 0xbf58476d1ce4e5b9ULL;
constexpr std::uint64_t kMixSecondMultiplier = 0x94d049bb133111ebULL;
constexpr int kMixFirstShift = 30;
constexpr int kMixSecondShift = 27;
constexpr int kMixFinalShift = 31;

// Compare finite values exactly; -0.0 and +0.0 are equal.
bool row_equal(RowView a, RowView b) {
    for (std::size_t k = 0; k < a.num.size(); ++k)
    {
        if (a.num[k] != b.num[k])
        {
            return false;
        }
    }
    for (std::size_t k = 0; k < a.cat.size(); ++k)
    {
        if (a.cat[k] != b.cat[k])
        {
            return false;
        }
    }
    return true;
}

std::uint64_t mix64(std::uint64_t z) {
    z += kSplitMixIncrement;
    z = (z ^ (z >> kMixFirstShift)) * kMixFirstMultiplier;
    z = (z ^ (z >> kMixSecondShift)) * kMixSecondMultiplier;
    return z ^ (z >> kMixFinalShift);
}

std::uint64_t row_hash(RowView row) {
    std::uint64_t hash = 0;
    for (double value : row.num)
    {
        if (value == 0.0)
        {
            value = 0.0;  // Equal signed zeros must hash identically.
        }
        hash = mix64(hash ^ std::bit_cast<std::uint64_t>(value));
    }
    for (Code code : row.cat)
    {
        hash = mix64(hash ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(code)));
    }
    return hash;
}

using HashedRow = std::pair<std::uint64_t, std::size_t>;

void check_hash_group(const Dataset& data,
                      std::span<const HashedRow> keys,
                      DatasetPolicy policy,
                      std::vector<unsigned char>* duplicates) {
    for (std::size_t p = 0; p < keys.size(); ++p)
    {
        const auto i = keys[p].second;
        if (duplicates && (*duplicates)[i])
        {
            continue;
        }
        const RowView first = data.row(static_cast<Idx>(i));
        for (std::size_t q = p + 1; q < keys.size(); ++q)
        {
            const auto j = keys[q].second;
            if (!row_equal(first, data.row(static_cast<Idx>(j))))
            {
                continue;
            }

            // Sorting the pairs orders the row IDs within each hash group.
            assert(i < j);
            if (policy == DatasetPolicy::Strict)
            {
                mixdex::detail::fail<std::invalid_argument>(
                    "Dataset: duplicate objects (all coordinates equal): rows " +
                    std::to_string(i) + " and " + std::to_string(j) +
                    "; Strict policy rejects duplicate rows");
            }
            assert(duplicates);
            (*duplicates)[j] = 1;
        }
    }
}

template <class T>
void copy_row_to_earlier_slot(std::vector<T>& block,
                              std::size_t width,
                              std::size_t from,
                              std::size_t to) {
    if (width == 0)
    {
        return;
    }
    std::copy_n(block.data() + from * width, width, block.data() + to * width);
}

}  // namespace

void Dataset::check_duplicates(DatasetPolicy policy,
                               const std::vector<unsigned char>& rows_dropped_already,
                               std::vector<unsigned char>* rows_duplicate) const {
    if (rows_duplicate)
    {
        rows_duplicate->assign(n_, 0);
    }
    if (n_ < 2)
    {
        return;
    }

    const bool skip_dropped = !rows_dropped_already.empty();

    // Hashes group candidates; coordinate comparisons confirm equality.
    // Skip missing rows already marked for removal.
    std::vector<HashedRow> keys;
    keys.reserve(n_);
    for (std::size_t i = 0; i < n_; ++i)
    {
        if (skip_dropped && rows_dropped_already[i])
        {
            continue;
        }
        keys.emplace_back(row_hash(row(static_cast<Idx>(i))), i);
    }
    std::sort(keys.begin(), keys.end());

    for (std::size_t a = 0; a < keys.size();)
    {
        std::size_t b = a + 1;
        while (b < keys.size() && keys[b].first == keys[a].first)
        {
            ++b;
        }
        check_hash_group(*this, std::span(keys).subspan(a, b - a), policy, rows_duplicate);
        a = b;
    }
}

void Dataset::drop_rows(const std::vector<unsigned char>& rows_missing,
                        const std::vector<unsigned char>& rows_duplicate) {
    const std::size_t n_num_f = n_num();
    const std::size_t n_cat_f = n_cat();

    const bool has_missing = !rows_missing.empty();
    assert(rows_duplicate.size() == n_);
    if (rows_duplicate.empty())
    {
        return;
    }

    std::size_t kept = 0;
    for (std::size_t i = 0; i < n_; ++i)
    {
        const bool missing = has_missing && rows_missing[i];
        if (missing || rows_duplicate[i])
        {
            if (missing)
            {
                ++report_.rows_dropped_missing;
            }
            else
            {
                ++report_.rows_dropped_duplicate;
            }
            continue;
        }
        if (kept != i)
        {
            copy_row_to_earlier_slot(num_data_, n_num_f, i, kept);
            copy_row_to_earlier_slot(cat_data_, n_cat_f, i, kept);
        }
        ++kept;
    }
    num_data_.resize(kept * n_num_f);
    cat_data_.resize(kept * n_cat_f);
    n_ = kept;
}

}  // namespace mixdex
