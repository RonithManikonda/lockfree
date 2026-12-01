# Benchmarks (Google Benchmark). Fetched if not found.
# bench_reference also compares against moodycamel::ConcurrentQueue (always
# fetched, pinned tag) and boost::lockfree (only if Boost is installed).
include(FetchContent)
find_package(benchmark QUIET)
if(NOT benchmark_FOUND)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.0)
  FetchContent_MakeAvailable(googlebenchmark)
endif()

set(LOCKFREE_BENCHMARKS
  bench_spsc
  bench_mpsc
  bench_mpmc
  bench_atomic_stack
  bench_reclamation
  bench_msq
  bench_locks
  bench_reference
)

foreach(bench ${LOCKFREE_BENCHMARKS})
  add_executable(${bench} ${bench}.cpp)
  target_link_libraries(${bench} PRIVATE lockfree benchmark::benchmark_main)
endforeach()

# moodycamel is a single header; only its include directory is needed.
# SOURCE_SUBDIR points at a folder with no CMakeLists.txt so its own build
# (an old cmake_minimum_required and install rules) never runs.
FetchContent_Declare(concurrentqueue
  GIT_REPOSITORY https://github.com/cameron314/concurrentqueue.git
  GIT_TAG v1.0.4
  SOURCE_SUBDIR header-only)
FetchContent_MakeAvailable(concurrentqueue)
target_include_directories(bench_reference SYSTEM PRIVATE ${concurrentqueue_SOURCE_DIR})

find_package(Boost 1.70 CONFIG QUIET)
if(Boost_FOUND)
  target_link_libraries(bench_reference PRIVATE Boost::headers)
  target_compile_definitions(bench_reference PRIVATE LOCKFREE_HAVE_BOOST_LOCKFREE)
  message(STATUS "bench_reference: comparing against boost::lockfree ${Boost_VERSION}")
else()
  message(STATUS "bench_reference: Boost not found, skipping boost::lockfree")
endif()
