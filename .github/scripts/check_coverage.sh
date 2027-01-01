#!/usr/bin/env bash
# The Debug target enables ASan and UBSan. Keep profiles separate per CTest binary.
set -euo pipefail
build=build/coverage
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER="${CXX:-clang++}" \
    -DMIXDEX_BUILD_TESTS=ON -DMIXDEX_BUILD_PYTHON=OFF -DUSE_OPENMP=OFF -DUSE_NATIVE=OFF \
    -DCMAKE_CXX_FLAGS="-fprofile-instr-generate -fcoverage-mapping"
cmake --build "$build" --parallel 4
export UBSAN_OPTIONS=halt_on_error=1
report=$(mktemp -d "$build/profiles-XXXXXX")
for binary in "$build"/test_*; do
    name=${binary##*/test_}
    LLVM_PROFILE_FILE="$PWD/$report/$name.raw" ctest --test-dir "$build" --no-tests=error \
        --output-on-failure --timeout 300 -R "^$name$"
    llvm-profdata merge -sparse "$report/$name.raw" -o "$report/$name.profdata"
    llvm-cov export "$binary" -instr-profile="$report/$name.profdata" -format=lcov \
        src include > "$report/$name.info"
done

# Count each source line once even when multiple executables instantiate it.
awk -F '[:,]' '
    /^SF:/ {file=$2}
    /^DA:/ {line=file SUBSEP $2; seen[line]=1; if ($3>0) hit[line]=1}
    END {
        if (!length(seen) || !length(hit)) exit 1
        printf "C++ line coverage (CTest, serial): %d/%d (%.2f%%)\n", length(hit), length(seen), 100*length(hit)/length(seen)
    }
' "$report"/*.info | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
