// Lock throughput: std::mutex vs TicketSpinlock vs McsLock vs a plain
// test-and-test-and-set spinlock, from 1 thread to twice the core count.
//
// Every thread loops: lock, a short critical section, unlock, then a little
// work outside the lock. The critical section bumps a shared counter and
// writes a couple of lines of shared data, so the data's cache lines move
// with the lock the way they would in real code. The outside work keeps the
// threads from being in a pure "lock, unlock, lock" loop where whoever just
// released wins again because its line is still hot.
//
// Counters beyond items_per_second:
//   reacquire  fraction of acquisitions where the previous holder was the
//              same thread. With N threads all waiting, a FIFO lock hands
//              off to someone else almost every time (close to 0); an unfair
//              lock lets the releasing thread grab it straight back (TAS, and
//              often std::mutex), which is good for throughput and bad for
//              everyone still waiting.
//   pinned     always 0 on macOS (see affinity.hpp).
//
// What to expect: TAS is fine at low thread counts and falls apart as every
// waiter hammers the one line. Ticket is fair but each unlock invalidates the
// serving_ line in every waiter. MCS hands off to one waiter's own line and
// should hold up best under contention. Past 14 threads (oversubscribed) the
// FIFO locks have a problem: the next ticket/node may belong to a thread
// that isn't running, and nobody else can take the lock in the meantime.
// std::mutex parks waiters in the kernel instead of spinning, so it's the
// one that degrades gracefully there.

#include <benchmark/benchmark.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

#include "affinity.hpp"
#include "lockfree/atomic_backoff.hpp"
#include "lockfree/detail/cache_line.hpp"
#include "lockfree/mcs_lock.hpp"
#include "lockfree/ticket_spinlock.hpp"

namespace {

// Test-and-test-and-set with exponential backoff: the baseline every
// textbook starts from. Waiters spin on a plain load (so they share the line
// while it's held) and only try the exchange once it looks free; all of them
// see "free" at the same moment, and all of them race for it.
class TasSpinlock {
public:
    void lock() noexcept {
        lockfree::Backoff backoff;
        for (;;) {
            if (!locked_.exchange(true, std::memory_order_acquire)) return;
            while (locked_.load(std::memory_order_relaxed)) backoff.pause();
        }
    }
    bool try_lock() noexcept {
        return !locked_.load(std::memory_order_relaxed) &&
               !locked_.exchange(true, std::memory_order_acquire);
    }
    void unlock() noexcept { locked_.store(false, std::memory_order_release); }

private:
    alignas(lockfree::detail::cache_line_size) std::atomic<bool> locked_{false};
};

// Data the critical section touches. Plain (non-atomic) fields: the lock is
// what makes this race-free, and a broken lock shows up as a wrong count.
struct alignas(lockfree::detail::cache_line_size) Protected {
    std::uint64_t count = 0;
    std::uint64_t last_holder = ~std::uint64_t{0};
    std::uint64_t reacquires = 0;
    alignas(lockfree::detail::cache_line_size) std::uint64_t payload[8] = {};
};

template <typename Lock>
struct Shared {
    Lock lock;
    Protected data;
};

// A few tens of ns of work outside the lock on the M4 Pro (its `yield` is
// close to a no-op). Short on purpose: the lock is the bottleneck.
inline void outside_work() {
    for (int i = 0; i < 64; ++i) lockfree::cpu_relax();
}

template <typename Lock>
void run_locks(benchmark::State& state, std::unique_ptr<Shared<Lock>>& sh) {
    const auto index = static_cast<std::uint64_t>(state.thread_index());
    const bool pinned = lockfree::bench::pin_current_thread(static_cast<int>(index));

    // Thread 0 builds the shared state before the start barrier; nobody else
    // touches it until the timed loop (see NOTES on bench setup).
    if (state.thread_index() == 0) sh = std::make_unique<Shared<Lock>>();

    for (auto _ : state) {
        {
            std::lock_guard guard(sh->lock);
            Protected& d = sh->data;
            ++d.count;
            if (d.last_holder == index) ++d.reacquires;
            d.last_holder = index;
            for (auto& word : d.payload) word += index;
        }
        outside_work();
    }

    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.threads());
    state.counters["pinned"] = benchmark::Counter(pinned ? 1 : 0, benchmark::Counter::kAvgThreads);
    if (state.thread_index() == 0) {
        // The loop ends on a barrier, so every thread is out of it by now
        // and reading without the lock is fine.
        const Protected& d = sh->data;
        const auto expected = static_cast<std::uint64_t>(state.iterations()) *
                              static_cast<std::uint64_t>(state.threads());
        if (d.count != expected) state.SkipWithError("lost updates: the lock let two threads in");
        state.counters["reacquire"] =
            static_cast<double>(d.reacquires) / static_cast<double>(d.count ? d.count : 1);
        sh.reset();
    }
}

void BM_StdMutex(benchmark::State& state) {
    static std::unique_ptr<Shared<std::mutex>> sh;
    run_locks(state, sh);
}

void BM_Tas(benchmark::State& state) {
    static std::unique_ptr<Shared<TasSpinlock>> sh;
    run_locks(state, sh);
}

void BM_Ticket(benchmark::State& state) {
    static std::unique_ptr<Shared<lockfree::TicketSpinlock>> sh;
    run_locks(state, sh);
}

void BM_Mcs(benchmark::State& state) {
    static std::unique_ptr<Shared<lockfree::McsLock>> sh;
    run_locks(state, sh);
}

// 1..14 is up to one thread per core; 28 is 2x oversubscribed.
void lock_threads(benchmark::internal::Benchmark* b) {
    for (int t : {1, 2, 4, 8, 14, 28}) b->Threads(t);
    b->UseRealTime();
}

} // namespace

BENCHMARK(BM_StdMutex)->Apply(lock_threads);
BENCHMARK(BM_Tas)->Apply(lock_threads);
BENCHMARK(BM_Ticket)->Apply(lock_threads);
BENCHMARK(BM_Mcs)->Apply(lock_threads);
