/// @file allocation_failure.hpp
/// @brief Provides allocation failure injection for a single test translation unit.

#pragma once
#include <cstddef>
#include <cstdlib>
#include <new>
#include <source_location>
#include <utility>

#include "test_check.hpp"

#if defined(__SANITIZE_THREAD__)
#define MIXDEX_TEST_TSAN
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define MIXDEX_TEST_TSAN
#endif
#endif

#ifndef MIXDEX_TEST_TSAN
// TSan provides its own new/delete interceptors.
namespace mixdex::test {
inline thread_local int allocations_before_failure = -1;

/// @brief Checks that the requested allocation fails in the calling thread.
/// @param skip Number of successful allocations before the injected failure.
/// @param action Operation expected to propagate std::bad_alloc.
/// @param location Location of the check.
template <class Action>
void check_allocation_failure(int skip,
                              Action&& action,
                              std::source_location location = std::source_location::current()) {
    allocations_before_failure = skip;
    check_throws<std::bad_alloc>(std::forward<Action>(action), {}, location);
    check_failure(allocations_before_failure != -1, "allocation failure not injected", location);
}
}  // namespace mixdex::test

void* operator new(std::size_t bytes) {
    using mixdex::test::allocations_before_failure;
    if (allocations_before_failure == 0)
    {
        allocations_before_failure = -1;
        throw std::bad_alloc();
    }
    if (allocations_before_failure > 0)
    {
        --allocations_before_failure;
    }
    if (void* p = std::malloc(bytes == 0 ? 1 : bytes))
    {
        return p;
    }
    throw std::bad_alloc();
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}
#endif
