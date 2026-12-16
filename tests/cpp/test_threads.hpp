/// @file test_threads.hpp
/// @brief Configures the thread count for parallel test scenarios.

#pragma once

#ifdef _OPENMP
#include <omp.h>
#endif

#include "test_check.hpp"

namespace mixdex::test {

/// @param count Requested OpenMP thread count, ignored in serial builds.
inline void set_threads(int count) {
#ifdef _OPENMP
    omp_set_num_threads(count);
    MIXDEX_CHECK(omp_get_max_threads() == count);
#else
    (void)count;
#endif
}

}  // namespace mixdex::test
