/// @file index.cpp

#include "mixdex/index/index.hpp"

namespace mixdex {

Index::Index(const Dataset& data, SearchMethod method, int leaf_size) :
    revision_(data),
    method_(method),
    leaf_size_(leaf_size),
    search_(make_search(data, method, leaf_size)) {
}

void Index::check_fresh() const {
    revision_.require_current("Index: Dataset has changed; rebuild the index");
}

}  // namespace mixdex
