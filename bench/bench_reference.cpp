// Our queues against the well-known ones, on the same workload as
// bench_mpmc: P producers and P consumers (1p1c .. 8p8c), one item per
// iteration, per-producer order checked by the consumers.
//
//   BM_Mpmc          lockfree::MpmcQueue, capacity 1024
//   BM_Moodycamel    moodycamel::ConcurrentQueue, implicit producers
//   BM_BoostQueue    boost::lockfree::queue, fixed-size 1024 (if Boost found)
//   BM_Mutex         std::mutex + std::deque, capacity 1024
//
// and at 1p1c only, the single-producer/single-consumer rings:
//
//   BM_Spsc          lockfree::SpscRingBuffer<1024>
//   BM_BoostSpsc     boost::lockfree::spsc_queue, capacity 1024 (if Boost found)
//
// Bounding: moodycamel's queue is unbounded, but try_enqueue never allocates,
// so building it with room for 1024 items and using only try_enqueue bounds
// it too. It's not an exact 1024: the room is handed out in 32-item blocks
// and a producer can hold a partly used block, so it's a little looser than
// ours. moodycamel only promises FIFO per producer, which is exactly what the
// consumers check.
//
// No token variant: with producer tokens each producer keeps the blocks it
// has used, and under a try_enqueue-only bound a producer that can't get a
// fresh block waits forever (it hung at 4p4c). Tokens only make sense with
// the allocating enqueue, which would need a credit window like bench_msq's.
//
// All queues wait the same way when full or empty (spin with Backoff).

#include <benchmark/benchmark.h>

#include <concurrentqueue.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "affinity.hpp"
#include "baseline_queues.hpp"
#include "lockfree/atomic_backoff.hpp"
#include "lockfree/mpmc_queue.hpp"
#include "lockfree/spsc_ring_buffer.hpp"

#if defined(LOCKFREE_HAVE_BOOST_LOCKFREE)
#include <boost/lockfree/queue.hpp>
#include <boost/lockfree/spsc_queue.hpp>
#endif

namespace {

constexpr std::size_t queue_capacity = 1024;

constexpr std::uint64_t tag(std::uint64_t producer, std::uint64_t seq) {
    return producer << 40 | seq;
}

// Adapters give every queue the try_push / try_pop interface run_mpmc uses.
struct BoundedMutexQueue : lockfree::bench::MutexQueue<std::uint64_t> {
    BoundedMutexQueue() : MutexQueue(queue_capacity) {}
};

struct Moodycamel {
    moodycamel::ConcurrentQueue<std::uint64_t> q{queue_capacity};
    bool try_push(std::uint64_t v) { return q.try_enqueue(v); }
    bool try_pop(std::uint64_t& v) { return q.try_dequeue(v); }
};

#if defined(LOCKFREE_HAVE_BOOST_LOCKFREE)
struct BoostQueue {
    // Fixed-size: nodes come from a preallocated array, so bounded_push
    // never allocates and fails when it's full, like ours.
    boost::lockfree::queue<std::uint64_t, boost::lockfree::capacity<queue_capacity>> q;
    bool try_push(std::uint64_t v) { return q.bounded_push(v); }
    bool try_pop(std::uint64_t& v) { return q.pop(v); }
};

struct BoostSpsc {
    boost::lockfree::spsc_queue<std::uint64_t, boost::lockfree::capacity<queue_capacity>> q;
    bool try_push(std::uint64_t v) { return q.push(v); }
    bool try_pop(std::uint64_t& v) { return q.pop(v); }
};
#endif

// Same shape as bench_mpmc's run_mpmc; see the notes there.
template <typename Queue>
void run_mpmc(benchmark::State& state, std::unique_ptr<Queue>& q) {
    const auto threads = static_cast<std::size_t>(state.threads());
    const std::size_t producers = threads / 2;
    const auto index = static_cast<std::size_t>(state.thread_index());
    const bool pinned = lockfree::bench::pin_current_thread(static_cast<int>(index));

    if (index == 0) q = std::make_unique<Queue>();

    bool out_of_order = false;
    if (index < producers) {
        std::uint64_t seq = 0;
        for (auto _ : state) {
            lockfree::Backoff backoff;
            while (!q->try_push(tag(index, seq))) backoff.pause();
            ++seq;
        }
    } else {
        std::vector<std::uint64_t> next(producers, 0);
        std::uint64_t value = 0;
        for (auto _ : state) {
            lockfree::Backoff backoff;
            while (!q->try_pop(value)) backoff.pause();
            const std::uint64_t p = value >> 40, seq = value & ((std::uint64_t{1} << 40) - 1);
            if (p >= producers || seq < next[p]) out_of_order = true;
            else next[p] = seq + 1;
        }
        // Group rate, not a per-thread average (see bench_mpmc).
        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.threads());
    }

    if (out_of_order) state.SkipWithError("consumer saw a producer's items out of order");
    state.counters["pinned"] = benchmark::Counter(pinned ? 1 : 0, benchmark::Counter::kAvgThreads);
    if (index == 0) {
        std::uint64_t leftover;
        if (q->try_pop(leftover)) state.SkipWithError("queue not empty after the run");
        q.reset();
    }
}

template <typename Queue>
void BM_Queue(benchmark::State& state) {
    static std::unique_ptr<Queue> q;
    run_mpmc(state, q);
}

using Mpmc = lockfree::MpmcQueue<std::uint64_t, queue_capacity>;
using Spsc = lockfree::SpscRingBuffer<std::uint64_t, queue_capacity>;
using Mutex = BoundedMutexQueue;

} // namespace

#define LOCKFREE_MPMC_SHAPES ->Threads(2)->Threads(4)->Threads(8)->Threads(16)->UseRealTime()

BENCHMARK(BM_Queue<Mpmc>)->Name("BM_Mpmc") LOCKFREE_MPMC_SHAPES;
BENCHMARK(BM_Queue<Moodycamel>)->Name("BM_Moodycamel") LOCKFREE_MPMC_SHAPES;
#if defined(LOCKFREE_HAVE_BOOST_LOCKFREE)
BENCHMARK(BM_Queue<BoostQueue>)->Name("BM_BoostQueue") LOCKFREE_MPMC_SHAPES;
#endif
BENCHMARK(BM_Queue<Mutex>)->Name("BM_Mutex") LOCKFREE_MPMC_SHAPES;

// SPSC structures are only correct with one thread on each side.
BENCHMARK(BM_Queue<Spsc>)->Name("BM_Spsc")->Threads(2)->UseRealTime();
#if defined(LOCKFREE_HAVE_BOOST_LOCKFREE)
BENCHMARK(BM_Queue<BoostSpsc>)->Name("BM_BoostSpsc")->Threads(2)->UseRealTime();
#endif
