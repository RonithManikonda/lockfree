# lockfree

[![ci](https://github.com/RonithManikonda/lockfree/actions/workflows/ci.yml/badge.svg)](https://github.com/RonithManikonda/lockfree/actions/workflows/ci.yml)

A from-scratch C++20 **lock-free data structures library**, built to learn
lock-free programming properly. It comes with a **verification harness**
(sanitizers, stress tests, a linearizability checker, a deterministic
interleaving scheduler) and a **benchmark suite** that compares it against a
mutex and against moodycamel's `ConcurrentQueue`.

Every structure has a design note in [`docs/`](docs/) that explains its
invariants and justifies each memory ordering. The numbers and what they
mean are in [docs/results.md](docs/results.md).

## Status

Complete. Each row has unit tests, a multi-threaded stress test, and a run
under TSan, ASan and UBSan on Linux (GCC and Clang) and macOS arm64.

| Structure / tool | What it is | Notes |
|---|---|---|
| `SpscRingBuffer<T, N>` | bounded single-producer/single-consumer ring, cached opposite index | [spsc_ring_buffer.md](docs/spsc_ring_buffer.md) |
| `MpmcQueue<T, N>` | bounded multi-producer/multi-consumer queue, per-cell sequence numbers (Vyukov) | [mpmc_queue.md](docs/mpmc_queue.md) |
| `MpscQueue<T>`, `MpscIntrusiveQueue` | unbounded many-to-one queue, one `exchange` per push (Vyukov) | [mpsc_queue.md](docs/mpsc_queue.md) |
| `AtomicStack<T>` | Treiber stack with tagged pointers; the ABA bug is reproduced first on `naive::TreiberStack` | [atomic_stack.md](docs/atomic_stack.md) |
| `HazardPointer`, `EpochGuard` | safe memory reclamation: hazard pointers and epoch-based reclamation | [reclamation.md](docs/reclamation.md) |
| `MichaelScottQueue<T, Reclaimer>` | unbounded MPMC queue on either reclaimer | [michael_scott_queue.md](docs/michael_scott_queue.md) |
| `SeqLock<T>` | sequence lock for snapshots, data copied through relaxed atomics (no data-race UB) | |
| `TicketSpinlock`, `McsLock` | FIFO spinlocks, for contrast with `std::mutex` | [locks.md](docs/locks.md) |
| `AtomicSharedPtr<T>` | lock-free atomic shared pointer with split reference counts | comments in the header |
| `tools/linearizability` | Wing-Gong/Lowe linearizability checker over recorded histories; `lin_check` CLI shrinks failures | |
| `tools/scheduler` | mini-Loom: random, PCT and bounded-exhaustive exploration, replayable seeds, shrinking, coverage | [adversarial_scheduler.md](docs/adversarial_scheduler.md) |

## Results in one paragraph

On an Apple M4 Pro (unpinned; details and caveats in
[docs/results.md](docs/results.md)), the SPSC ring moves **~400 M items/s**
with a **138 ns** round trip, against ~50 M/s and 2.6 µs for a mutex queue.
The bounded MPMC queue does **~150 M/s at 1p1c**, 3-9x a mutex and 4-6x
moodycamel's `ConcurrentQueue` on the same bounded workload. From 4
producers + 4 consumers up, every queue fights over a few cache lines and a
plain `std::mutex` wins. The results page explains why, and what each
structure's cliff looks like.

## Usage

Header-only: add `include/` to your include path (or link the `lockfree` CMake
target) and include what you need.

```cpp
#include <lockfree/spsc_ring_buffer.hpp>

#include <cstdio>
#include <string>
#include <thread>

int main() {
    // Capacity must be a power of two; all N slots are usable.
    lockfree::SpscRingBuffer<std::string, 1024> q;

    // Exactly one thread pushes and exactly one pops.
    std::thread producer([&] {
        for (int i = 0; i < 100; ++i) {
            while (!q.try_push("msg " + std::to_string(i))) std::this_thread::yield();
        }
    });

    for (int received = 0; received < 100;) {
        if (auto s = q.try_pop()) {  // std::optional<std::string>
            std::puts(s->c_str());
            ++received;
        } else {
            std::this_thread::yield();
        }
    }
    producer.join();
}
```

`try_push` / `try_pop` never block: they return `false` (or an empty
`optional`) when the queue is full or empty, and the caller decides whether to
spin, yield, or do something else. `try_emplace(args...)` constructs in place.

## How it's verified

Lock-free bugs hide in rare interleavings and in reorderings that x86
doesn't do, so no single technique is trusted on its own:

- **Sanitizers.** `scripts/check.sh` builds and tests Debug, TSan, ASan and
  UBSan configs; CI runs it on Ubuntu (GCC, Clang) and macOS arm64.
- **ARM.** Development and the macOS CI jobs run on Apple Silicon, which is
  weakly ordered. A missing acquire/release shows up there, where x86's
  stronger ordering would hide it.
- **Stress tests** with seeded random delays (`LOCKFREE_SEED` replays a run,
  `LOCKFREE_STRESS_SCALE` makes it longer).
- **Mutation checks.** For each structure, a memory ordering was weakened or
  a step removed on purpose, to confirm a test actually fails. The design notes
  record which test catches each one.
- **Linearizability checking.** Stress runs record timestamped operations,
  and the checker proves that some legal sequential order explains them (or
  shrinks a counterexample).
- **Adversarial scheduler.** The structures use `lockfree::detail::atomic`.
  In test builds every atomic access becomes a yield point that a seeded
  controller drives. It found the Treiber ABA bug on its own (PCT, run 417)
  and a missing hazard-pointer re-check in the MS queue (run 11), and every
  failure replays exactly from its seed.

## Benchmarks

`bench/` holds Google Benchmark suites for each structure, a lock bench up
to 28 threads, reclamation read/update costs, and `bench_reference`
(moodycamel, plus `boost::lockfree` when Boost is installed). Throughput is
reported for the whole group of threads, and latency as p50/p99/p99.9
percentiles, not means.

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DLOCKFREE_BUILD_TESTS=OFF -DLOCKFREE_BUILD_TOOLS=OFF
cmake --build build-release -j
scripts/plot_bench.py                    # all benches -> docs/results/*.md, *.png, raw/*.json
scripts/plot_bench.py bench_mpmc --repetitions 5
```

## Layout

```
include/lockfree/       header-only structures
  detail/atomic_ref.hpp   atomic shim (std::atomic, or scheduler-controlled in test builds)
  naive/                  deliberately broken versions (pre-fix ABA stack)
test/                   GTest unit, stress, linearizability and interleaving tests
bench/                  Google Benchmark suites
tools/
  linearizability/        checker, recorder, lin_check CLI
  scheduler/              deterministic interleaving controller (mini-Loom)
scripts/                check.sh (all verification configs), plot_bench.py
docs/                   per-structure design notes, results.md, results/
```

## Build and test

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Everything (Debug, TSan, ASan, UBSan) with one pass/fail:

```bash
scripts/check.sh            # or e.g. scripts/check.sh tsan asan
```

One sanitizer by hand: `-DLOCKFREE_SANITIZER=thread|address|undefined`.
Options: `LOCKFREE_BUILD_TESTS`, `LOCKFREE_BUILD_BENCH`, `LOCKFREE_BUILD_TOOLS`
(all ON by default).

## Requirements

- C++20 compiler (Clang or GCC)
- CMake >= 3.20
- GTest, Google Benchmark and moodycamel's queue are fetched automatically;
  Boost is optional
- Python 3 (+ matplotlib for charts) for `scripts/plot_bench.py`
