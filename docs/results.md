# Results

Numbers from one machine, what they say, and what they don't. Every table
below comes from `scripts/plot_bench.py`. The per-bench pages under
[`results/`](results/) have the charts and the raw Google Benchmark JSON.

## Setup

- Apple M4 Pro, 14 cores (10 performance in two 5-core clusters, 4
  efficiency), macOS 26, arm64, Apple clang 21, CMake Release build.
- **Unpinned.** macOS doesn't support thread affinity on Apple Silicon
  (`THREAD_AFFINITY_POLICY` returns `KERN_NOT_SUPPORTED`), so the scheduler
  places threads wherever it likes, efficiency cores included.
- One run per point, `--benchmark_min_time=0.3s`, on a laptop that was doing
  other things. Repeat runs move multi-threaded numbers by 2x or more, and
  the mutex baselines are the noisiest. Read the shapes, not the third digit.
  For tighter numbers: `scripts/plot_bench.py --repetitions 5`.
- Rates are **items per second for the whole group** (M = millions), not a
  per-thread average. "2 threads" in a queue bench means 1 producer and 1
  consumer; 16 means 8 and 8, which is more threads than cores.

## Headline

| | result |
|---|---|
| SPSC ring, 1p1c | **394-483 M items/s**, 8-47x a mutex queue; round trip 138 ns vs 2.6 µs |
| Bounded MPMC, 1p1c / 2p2c | **149-153 / 81-99 M/s**, 3-9x a mutex, 4-6x moodycamel |
| Bounded MPMC, 4p4c and up | **5-16 M/s, loses to a mutex** (22-35 M/s) |
| Reader cost: hazard pointer vs epoch | HP protect ≈ a plain load; epoch pin ~2.5x dearer uncontended |
| Fair spinlocks (ticket, MCS) at 14-28 threads | collapse to 0.02-3 M/s, `std::mutex` holds ~100 M/s |

The short version: **the lock-free structures win clearly while contention
is low and lose once 8+ threads hammer the same cache lines.** That's the
expected result for this kind of microbenchmark, and the rest of this page
explains why.

## SPSC ring buffer

| capacity | 64 | 1024 | 65536 |
|---|---|---|---|
| `SpscRingBuffer` | 319 | 394 | 27.1 |
| mutex + deque | 6.76 | 51.6 | 75.8 |

Round trip (ping-pong, one item each way): **138 ns** vs **2566 ns** for
the mutex queue.

With one writer per index, a push is a plain store plus one release store.
The cached opposite index means the producer only reads the consumer's
cache line when its cache says the ring is full
([design notes](spsc_ring_buffer.md)). That's why the ring does 300-480 M/s
at small capacities.

**The 65536 cliff** (open since step 7): with a big ring the producer runs
far ahead, the ring sits full, and every push has to reload the consumer's
index, so the cached index stops helping. On top of that, 64K × 8 bytes is
512 KB of slots streaming through the cache. The mutex queue doesn't care,
because its deque is just as big either way. A batched refresh of the cached
index is the obvious next experiment.

## MPMC, against the reference queues

`bench_reference`, all bounded to ~1024 items, per-producer order checked:

| threads (P + C) | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| `MpmcQueue` | 153 | 80.7 | 4.81 | 16.2 |
| moodycamel `ConcurrentQueue` | 26.9 | 17.3 | 8.22 | 9.43 |
| mutex + deque | 16.9 | 24.6 | 29.3 | 34.6 |
| `SpscRingBuffer` (1p1c only) | 483 | | | |

At 1p1c and 2p2c the Vyukov queue is far ahead: one CAS on the position
counter and one store to the cell's sequence number, with no allocation.
moodycamel pays for its generality there: block lookup per item, and
implicit producers found through a hash table. It was built for many
producers that each push in bulk, and this bench pushes one item at a time.

From 4p4c on, everything converges and the **mutex wins**. Every
`try_push` CASes the same `enqueue_pos_` line and every `try_pop` the same
`dequeue_pos_` line, so each operation is a cache-line transfer between
cores. Eight threads spread over both P-core clusters (and possibly the
E-cores) pay cross-cluster latency on every one. A mutex serializes too, but
the holder does many operations while the line stays in its cache, and the
waiters sleep instead of adding traffic. 128-byte padding helped about 1.6x
at 4p4c but didn't change the shape ([mpmc notes](mpmc_queue.md)).
Boost isn't installed on this machine, so `boost::lockfree` isn't in the
table. The bench picks it up automatically where Boost is found.

## MPSC (N producers, 1 consumer)

| threads (N + 1) | 2 | 3 | 5 | 9 |
|---|---|---|---|---|
| `MpscIntrusiveQueue` (recycled nodes) | 199 | 26.8 | 30.8 | 19.1 |
| `MpscQueue` (allocates per push) | 8.73 | 16.2 | 20.7 | 9.66 |
| `MpmcQueue` | 146 | 155 | 17.4 | 4.77 |
| mutex + deque | 62.6 | 31.0 | 18.6 | 8.72 |

Allocation dominates `MpscQueue`: the intrusive version with the same
algorithm and recycled nodes is 1.6-23x faster. The producer side is a single
`exchange` on the tail, so it scales better than MPMC's CAS loop at 9
threads (19 vs 4.8 M/s). The consumer side never contends.

## Atomic stack (Treiber, tagged pointers)

| threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| `AtomicStack` | 72.2 | 9.42 | 14.2 | 4.00 |
| mutex stack | 128 | 13.4 | 28.6 | 44.4 |

The stack has a single hot spot, the head, and each push/pop pair here is
four contended CASes (items list and node free list). With nothing to spread
the traffic, the lock-free stack loses at every thread count. That is the
textbook argument for elimination/backoff arrays, which were out of scope.
The stack exists to show ABA and its fix ([notes](atomic_stack.md)), not to
be fast.

## Safe memory reclamation

| threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| read, no protection | 978 | 1916 | 3408 | 6742 |
| read under a hazard pointer | 1302 | 2514 | 4182 | 7366 |
| read under an epoch guard | 414 | 804 | 1501 | 2406 |
| update + `delete` (unsafe baseline) | 71.9 | 15.8 | 17.8 | 14.1 |
| update + HP retire | 55.3 | 27.4 | 22.9 | 16.6 |
| update + epoch retire | 46.0 | 19.3 | 18.9 | 13.0 |

Readers scale linearly with every scheme because nothing is shared on the
read side. The hazard-pointer read lands within noise of an unprotected
read: protect is a store and a re-load, both to lines this thread already
owns. The epoch guard costs ~12 ns more per pin here. Its constructor is out
of line and does two thread-local lookups, and an inlined fast path is the
open fix ([notes](reclamation.md)). On the update side, deferring frees is
no slower than freeing immediately once there's contention; the allocator
is the bottleneck either way.

## Michael-Scott queue

| threads (P + C) | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| MS queue, hazard pointers | 12.7 | 6.94 | 3.20 | 2.02 |
| MS queue, epochs | 12.3 | 8.93 | 3.44 | 1.79 |
| `MpmcQueue` (same credit window) | 40.1 | 10.4 | 4.82 | 3.05 |
| `MpmcQueue`, no window | 154 | 72.3 | 5.64 | 18.3 |
| mutex + deque | 50.6 | 21.2 | 22.1 | 31.9 |

The unbounded queue allocates a node per push and reclaims it later, so it
sits 3x under the bounded MPMC at 1p1c. HP and EBR are within noise of each
other. All queues here run behind a shared 1024-credit window, so the MS
queue can't run away. The window alone costs MPMC ~4x at 1p1c, which is
why these numbers are lower than in the MPMC section. A per-producer window
would measure the queues more cleanly ([notes](michael_scott_queue.md)).

## Locks

| threads | 1 | 2 | 4 | 8 | 14 | 28 |
|---|---|---|---|---|---|---|
| `std::mutex` | 195 | 150 | 44.3 | 72.6 | 93.2 | 107 |
| test-and-set spinlock | 333 | 298 | 146 | 17.8 | 33.5 | 136 |
| `TicketSpinlock` | 333 | 16.2 | 11.6 | 4.21 | 2.70 | 0.02 |
| `McsLock` | 300 | 8.22 | 7.78 | 3.50 | 0.59 | 0.09 |

The critical section is tiny, so the lock itself is the whole cost. Unfair
locks (TAS, the mutex) let the same thread re-acquire while the line is
still in its cache. Fair FIFO locks must hand off to the next waiter in
line, which costs a cross-core transfer every time. Past 14 threads some
waiter is always descheduled, and nobody may skip it, so throughput
collapses by four orders of magnitude. Full discussion in [locks.md](locks.md).

## What I'd do with more time

- Run the suite on a Linux box with pinning (the code path exists and CI
  compiles it) to separate placement noise from real effects.
- `perf stat` / Instruments counters for the MPMC cliff, to confirm it's
  coherence traffic and not something sillier.
- Batched cached-index refresh for the SPSC large-capacity cliff.
- An inlined fast path for `EpochGuard`.
- A per-producer credit window in `bench_msq`.
