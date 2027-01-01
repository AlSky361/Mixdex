cmake_minimum_required(VERSION 3.20)
project(mixdex VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(USE_OPENMP "Enable OpenMP" OFF)
option(MIXDEX_BUILD_PYTHON "Build Python bindings" ON)
option(USE_NATIVE "Enable -march=native" OFF)
option(USE_O3 "Enable -O3 instead of -O2" ON)

if(USE_OPENMP)
    include(cmake/mixdexOpenMP.cmake)
endif()

if(MIXDEX_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
endif()

# The static library is linked into a Python shared module; Linux requires PIC.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(mixdex_lib STATIC
    src/types.cpp
    src/data/categorical.cpp
    src/data/encoding.cpp
    src/data/record_schema.cpp
    src/data/dataset_validation.cpp
    src/data/dataset_rows.cpp
    src/data/dataset_columns.cpp
    src/data/dataset_weights.cpp
    src/quantile.cpp
    src/scale.cpp
    src/distance.cpp
    src/synthetic/synthetic.cpp
    
    src/utils/fm_heap.cpp
    src/utils/graph.cpp
    src/utils/uf.cpp
    src/utils/uf_members.cpp

    src/algorithms/dbscan/dbscan.cpp
    src/density/hierarchy.cpp
    src/algorithms/knn/knn_classifier.cpp
    src/algorithms/outlier/knn_outlier.cpp
    src/algorithms/outlier/lof.cpp
    src/algorithms/hdbscan/cond_tree.cpp
    src/algorithms/hdbscan/cond_tree_extract.cpp
    src/algorithms/hdbscan/cond_tree_fastpath.cpp
    src/algorithms/hdbscan/cond_tree_slowpath.cpp
    src/algorithms/hdbscan/glosh.cpp
    src/algorithms/hdbscan/hdbscan.cpp
    
    src/index/ball_tree.cpp
    src/index/node_categories.cpp
    src/index/ball_tree_bounds.cpp
    src/index/factory.cpp
    src/index/index.cpp
    src/index/filtered.cpp
    
    src/mst/dt_boruvka.cpp
    src/mst/dt_boruvka_state.cpp
    src/mst/dt_boruvka_traversal.cpp
    src/mst/boruvka.cpp
    src/mst/mst_compare.cpp
)

target_include_directories(mixdex_lib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(mixdex_lib PUBLIC Threads::Threads)
target_compile_features(mixdex_lib PUBLIC cxx_std_20)
set_target_properties(mixdex_lib PROPERTIES EXPORT_NAME mixdex)
include(GNUInstallDirs)
install(FILES LICENSE THIRD_PARTY_NOTICES.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/mixdex COMPONENT CppDevelopment)
install(DIRECTORY LICENSES/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/mixdex/LICENSES COMPONENT CppDevelopment
    FILES_MATCHING PATTERN "*.txt")
include(CMakePackageConfigHelpers)
install(TARGETS mixdex_lib EXPORT mixdexTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT CppDevelopment)
install(DIRECTORY include/mixdex DESTINATION include COMPONENT CppDevelopment)
install(EXPORT mixdexTargets NAMESPACE mixdex:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mixdex
    COMPONENT CppDevelopment)
configure_package_config_file(cmake/mixdexConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/mixdexConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mixdex)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/mixdexConfigVersion.cmake
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES cmake/mixdexOpenMP.cmake ${CMAKE_CURRENT_BINARY_DIR}/mixdexConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/mixdexConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mixdex COMPONENT CppDevelopment)

# Keep arithmetic order identical in the library and inline algorithms.
if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" AND NOT MSVC)
    target_compile_options(mixdex_lib PUBLIC -fno-fast-math -ffp-contract=off)
elseif(MSVC)
    target_compile_options(mixdex_lib PUBLIC /fp:strict)
endif()

if(MSVC)
    # Use UTF-8 source encoding; prevent Windows min/max macros.
    target_compile_options(mixdex_lib PRIVATE
        /W4 /permissive- /utf-8
        $<$<CONFIG:Release>:/O2>
    )
    target_compile_definitions(mixdex_lib PUBLIC NOMINMAX)
else()
    if(USE_O3)
        target_compile_options(mixdex_lib PRIVATE $<$<CONFIG:Release>:-O3>)
    else()
        target_compile_options(mixdex_lib PRIVATE $<$<CONFIG:Release>:-O2>)
    endif()

    if(USE_NATIVE)
        target_compile_options(mixdex_lib PRIVATE $<$<CONFIG:Release>:-march=native>)
    endif()

    target_compile_options(mixdex_lib PRIVATE $<$<CONFIG:Debug>:-O0 -g>)

    target_compile_options(mixdex_lib PRIVATE
        -Wall
        -Wextra
        -Wshadow
        -Wconversion
        -Wsign-compare
        -Wno-unused-parameter
        # Keep signed internal indices; Dataset checks INT_MAX. Suppress Clang sign-conversion noise.
        -Wno-sign-conversion
    )

    target_compile_options(mixdex_lib PRIVATE
        $<$<CONFIG:Debug>:
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
        >
    )
    # Propagate sanitizer runtimes to executables linking the static library.
    target_link_options(mixdex_lib PUBLIC
        $<$<CONFIG:Debug>:
            -fsanitize=address,undefined
        >
    )
endif()

if(USE_OPENMP)
    if(MSVC)
        target_compile_options(mixdex_lib PUBLIC ${MIXDEX_MSVC_OPENMP_FLAG})
    else()
        target_link_libraries(mixdex_lib PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

if(MIXDEX_BUILD_PYTHON)
pybind11_add_module(mixdex
    python/bindings/bindings.cpp
    python/bindings/common.cpp
    python/bindings/bind_data.cpp
    python/bindings/bind_encoding.cpp
    python/bindings/bind_density.cpp
    python/bindings/bind_index.cpp
    python/bindings/bind_mst.cpp
    python/bindings/bind_algorithms.cpp
    python/bindings/bind_hdbscan.cpp
)

# Use one file list for local builds and installed wheels.
set(MIXDEX_PYTHON_SOURCES
    mixdex_catalog.py
    mixdex_preprocessing.py
    mixdex_encoding.py
    mixdex_schema.py
    _mixdex_catalog/__init__.py
    _mixdex_catalog/filters.py
    _mixdex_catalog/persistence.py
    _mixdex_catalog/snapshot.py
    _mixdex_catalog/source.py
    _mixdex_catalog/storage.py
    _mixdex_catalog/transform.py
)
foreach(module IN LISTS MIXDEX_PYTHON_SOURCES)
    configure_file("python/${module}" "${CMAKE_CURRENT_BINARY_DIR}/${module}" COPYONLY)
    get_filename_component(package "${module}" DIRECTORY)
    if(NOT package)
        set(package ".")
    endif()
    install(FILES "python/${module}" DESTINATION "${package}" COMPONENT PythonRuntime)
endforeach()

target_link_libraries(mixdex PRIVATE
    mixdex_lib
)
target_compile_options(mixdex PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)

set_target_properties(mixdex PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(mixdex PROPERTIES LIBRARY_OUTPUT_DIRECTORY_${config} "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_${config} "${CMAKE_BINARY_DIR}")
endforeach()
install(TARGETS mixdex LIBRARY DESTINATION . COMPONENT PythonRuntime
    RUNTIME DESTINATION . COMPONENT PythonRuntime)
endif()

# Enable C++ tests with -DMIXDEX_BUILD_TESTS=ON; run with ctest.
option(MIXDEX_BUILD_TESTS "Build C++ tests" OFF)
if(MIXDEX_BUILD_TESTS)
    enable_testing()
    function(mixdex_add_test name)
        add_executable(test_${name} tests/cpp/test_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE mixdex_lib)
        add_test(NAME ${name} COMMAND test_${name})
    endfunction()

    mixdex_add_test(encoding)
    mixdex_add_test(record_schema)
    mixdex_add_test(dataset_contracts)
    mixdex_add_test(numeric_contracts)
    mixdex_add_test(search_contracts)
    mixdex_add_test(graph)
    mixdex_add_test(tree_value_semantics)
    mixdex_add_test(strided_span)
    mixdex_add_test(parallel)
    mixdex_add_test(uf)
    mixdex_add_test(fixed_max_heap)
    mixdex_add_test(rollback_uf)
    mixdex_add_test(quantile)
    mixdex_add_test(distance_extremes)
    mixdex_add_test(scale_validation)
    mixdex_add_test(dt_boruvka)
    mixdex_add_test(duplicates)
    mixdex_add_test(weights)
    mixdex_add_test(cond_tree_snapshot)
    mixdex_add_test(cond_tree_mcs1)
    mixdex_add_test(mst_determinism)
    mixdex_add_test(hdbscan_determinism)
    mixdex_add_test(parallel_algorithms)

    # Compile each header independently to catch hidden include-order dependencies.
    file(GLOB_RECURSE MIXDEX_HEADERS RELATIVE ${CMAKE_SOURCE_DIR}/include
         ${CMAKE_SOURCE_DIR}/include/mixdex/*.hpp ${CMAKE_SOURCE_DIR}/include/mixdex/*.ipp)
    set(MIXDEX_HEADER_CHECK_SOURCES "")
    foreach(h ${MIXDEX_HEADERS})
        string(MAKE_C_IDENTIFIER ${h} h_id)
        set(gen ${CMAKE_BINARY_DIR}/header_check/${h_id}.cpp)
        file(WRITE ${gen} "#include \"${h}\"\n")
        list(APPEND MIXDEX_HEADER_CHECK_SOURCES ${gen})
    endforeach()
    add_library(mixdex_header_check OBJECT ${MIXDEX_HEADER_CHECK_SOURCES})
    target_link_libraries(mixdex_header_check PRIVATE mixdex_lib)
endif()
