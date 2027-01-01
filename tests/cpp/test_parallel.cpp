/// @file test_parallel.cpp

// Check parallel_for coverage, index types, schedules and exception propagation.
// Enable with MIXDEX_BUILD_TESTS and run with ctest.
#include <atomic>
#include <barrier>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/parallel.hpp"
#include "test_check.hpp"

namespace {

using namespace mixdex;
using mixdex::test::check_throws;
using mixdex::test::check_throws_matching;

template <Schedule S, class Index>
void check_narrow_index_coverage(Index count) {
    std::vector<char> seen(static_cast<std::size_t>(count), 0);
    parallel_for<S>(count, [&](auto i) {
        seen[static_cast<std::size_t>(i)] = 1;
    });
    for (const char visited : seen)
    {
        MIXDEX_CHECK(visited == 1);
    }
}

template <Schedule S>
void check_schedule() {
    std::vector<int> v(10000, 0);
    parallel_for<S>(static_cast<int>(v.size()), [&](int i) {
        v[i] = i + 1;
    });
    for (int i = 0; i < static_cast<int>(v.size()); ++i)
    {
        MIXDEX_CHECK(v[i] == i + 1);
    }

    std::vector<char> seen(5000, 0);
    parallel_for<S>(static_cast<std::size_t>(seen.size()), [&](std::size_t i) {
        seen[i] = 1;
    });
    for (char c : seen)
    {
        MIXDEX_CHECK(c == 1);
    }

    check_narrow_index_coverage<S>(std::uint8_t{200});
    check_narrow_index_coverage<S>(std::uint16_t{40000});

    check_throws<std::length_error>([] {
        parallel_for<S>(std::numeric_limits<unsigned long long>::max(), [](auto) {
            MIXDEX_CHECK(false);
        });
    });
    check_throws<std::runtime_error>(
        [] {
            parallel_for<S>(static_cast<long long>(10000), [](long long i) {
                if (i == 4321)
                {
                    throw std::runtime_error("boom");
                }
            });
        },
        "boom");
}

void check_parallel_failures() {
    detail::ExceptionSink sink;
    std::barrier both_running(2);
    auto work = [&](unsigned index, const char* message) {
        sink.run(index, [&] {
            both_running.arrive_and_wait();
            throw std::runtime_error(message);
        });
    };
    std::thread first(work, 0U, "first");
    std::thread second(work, 1U, "second");
    first.join();
    second.join();

    sink.run(2, [] {
        MIXDEX_CHECK(false);
    });
    check_throws_matching<std::runtime_error>(
        [&] {
            sink.rethrow_if_failed();
        },
        [](std::string_view message) {
            return message == "first";
        });
}

void check_contended_counter() {
    constexpr int kWorkers = 8;
    constexpr int kIncrements = 100000;
    std::barrier start(kWorkers);
    std::atomic<Count> count{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < kWorkers; ++i)
    {
        threads.emplace_back([&] {
            start.arrive_and_wait();
            for (int j = 0; j < kIncrements; ++j)
            {
                detail::increment_count(count);
            }
        });
    }
    for (auto& thread : threads)
    {
        thread.join();
    }
    MIXDEX_CHECK(count == kWorkers * kIncrements);
}

void check_empty_and_invalid_ranges() {
    bool called = false;
    parallel_for(0, [&](int) {
        called = true;
    });
    check_throws<std::invalid_argument>([&] {
        parallel_for(-5, [&](int) {
            called = true;
        });
    });
    MIXDEX_CHECK(!called);
}

void check_worker_allocation_failure() {
    check_throws<std::bad_alloc>([] {
        parallel_for(1000, [](int i) {
            if (i % 7 == 3)
            {
                throw std::bad_alloc();
            }
        });
    });
}

}  // namespace

int main() {
    check_parallel_failures();
    check_contended_counter();
    check_schedule<Schedule::Static>();
    check_schedule<Schedule::Dynamic>();
    check_schedule<Schedule::Guided>();
    check_empty_and_invalid_ranges();
    check_worker_allocation_failure();
    return 0;
}
