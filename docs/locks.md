# Spinlocks: TicketSpinlock and McsLock

`include/lockfree/ticket_spinlock.hpp` and `include/lockfree/mcs_lock.hpp`. Not lock-free, obviously:
they're here because they're built from the same atomics and orderings as everything else, and
because the comparison with `std::mutex` says a lot about when spinning is a good idea at all.

```cpp
lockfree::TicketSpinlock t;
{ std::lock_guard g(t); /* ... */ }

lockfree::McsLock m;
{ std::lock_guard g(m); /* ... */ }            // node from a per-thread cache
{ lockfree::McsLock::ScopedLock g(m); }        // node on the stack, no allocation
```

Both are Lockable (`lock` / `try_lock` / `unlock`), FIFO, and not recursive. `try_lock` on both
succeeds only when nobody holds *or waits*, so it never jumps the queue.

## Three ways to wait for one bit

**Test-and-test-and-set (TAS).** One flag. Waiters spin reading it and try an `exchange` when it
looks free. It's the baseline in `bench/bench_locks.cpp`, not part of the library. When the holder
releases, every waiter sees "free" at the same moment and they all race with an `exchange`. One
wins, and the others pull the line back and forth for nothing. Nothing about it is ordered: the
winner is whoever's request reaches the line first, and that's usually the thread that just let go,
since the line is still in its cache.

**Ticket.** Two counters: `next_` (take a number) and `serving_` (now serving). `lock` is one
`fetch_add` on `next_`, then wait until `serving_` equals your number. `unlock` bumps `serving_`.
Arrival order is the `fetch_add` order, so it's FIFO and nobody starves. But every waiter polls the
same `serving_` line. Each unlock writes it, which invalidates it in every waiter's cache at once,
and all of them re-fetch it to find out whose turn it is. That's O(waiters) coherence traffic per
hand-off, for a result only one of them cares about. Proportional backoff (pause about
`my - serving_` hand-off times before looking again) cuts down how often the line gets re-fetched,
but it doesn't change who has to look.

**MCS.** A queue of nodes, one per waiter. `lock` swaps your node into `tail_` and links it behind
the old tail, then spins on *your own node's* `locked` flag. `unlock` clears the successor's flag.
Each waiter spins on a line nobody else reads, and a hand-off touches exactly one other cache.
That's *local spinning*: the traffic per hand-off is constant, however many threads are waiting.

### The one subtle part of MCS

`lock` makes two separate writes: the `tail_` exchange, then `pred->next = &me`. Between the two, a
waiter is in the queue (it owns the tail) but not linked. If the holder unlocks in that window, it
sees `next == nullptr` and tries to CAS `tail_` from itself to null. That fails, because `tail_` moved.
So someone is behind it, and the holder has to wait for the link before it can hand off. It can't just
leave, because the link would then land in a node it no longer owns. The test
`McsLock.UnlockWaitsForASuccessorThatHasNotLinkedYet` freezes a waiter in exactly that window with
the `mcs_lock_enqueued` hook.

## Memory orderings

The rule is the same as for any lock: the previous holder's critical section must happen-before the
next one's.

| Lock   | Release side (unlock)                     | Acquire side (lock)                      |
|--------|-------------------------------------------|------------------------------------------|
| TAS    | `store(false, release)`                   | `exchange(true, acquire)`                |
| Ticket | `serving_.store(now + 1, release)`        | `serving_.load(acquire)` sees my ticket  |
| MCS    | `succ->locked.store(false, release)`, or the `tail_` CAS to null (release) | `me.locked` load (acquire), or the `tail_` exchange (acq_rel) when the lock was free |

The ticket `fetch_add` is relaxed: it only fixes your place in line, and what you need from the
previous holder arrives through `serving_`. MCS needs a bit more. The link store
`pred->next = &me` is release, so the holder that reads it (acquire) also sees `me.locked == true`
and can't have its `false` overwritten by our earlier reset. `try_lock`'s CAS on `tail_` has to be
acq_rel for the same reason as the exchange. Mutation checks (NOTES.md) confirm TSan catches a
relaxed unlock store in both locks right away.

## Numbers

`bench_locks`, M4 Pro (14 cores: 10 P + 4 E), unpinned. Each thread loops lock, a short critical
section that writes a counter and two lines of shared data, unlock, and a few tens of ns of work
outside. The outside work is short on purpose, so the lock stays saturated. M ops/s:

| threads    |   1 |   2 |    4 |   8 |   14 |    28 |
|------------|----:|----:|-----:|----:|-----:|------:|
| std::mutex | 196 | 143 |   43 |  72 |   93 |   116 |
| TAS        | 333 | 285 |  169 |  22 |   34 |   145 |
| Ticket     | 333 |  16 | 11.6 | 4.1 | 0.15 | 0.015 |
| MCS        | 223 | 9.7 | 10.8 | 3.5 | 0.25 |  0.07 |

The `reacquire` counter (how often the releasing thread was also the next holder) is the key to
reading this. For TAS and `std::mutex` it's ~0.99. For ticket and MCS it's ~0.

- **Uncontended (1 thread)**, ticket and TAS are a single atomic RMW. MCS pays for the per-thread
  node cache plus an exchange and a CAS.
- **Contended, up to the core count.** The unfair locks "win" because the lock almost never leaves
  the core that holds it. The same thread runs a long streak of critical sections with everything
  hot in L1, and the others wait. The FIFO locks do exactly what they promise: every acquisition goes
  to a different thread, so every critical section starts by pulling the lock line *and* the data
  lines over from another core (~100 ns each on this chip). Fairness costs one cross-core transfer
  per operation, and this bench makes that the whole cost. With real work outside the lock, the gap
  shrinks, and with a big enough critical section it's noise.
- **Ticket vs MCS** only separates at high waiter counts, when the ticket lock's broadcast traffic
  grows. On this chip the difference is small next to the hand-off itself.
- **14 and 28 threads** is where the FIFO locks fall off a cliff (100-1000x). See the next section.

## Why spinlocks hurt when oversubscribed

A FIFO lock has to go to the next thread in line. If the OS has descheduled that thread (more
threads than cores, or here 14 threads on a machine that's also running other things), the lock sits
unused for a whole scheduling quantum (milliseconds) while every other waiter spins burning a core.
That's *lock-waiter preemption*. The yields after `yield_after` polls help the preempted thread get
back on, but only as fast as the scheduler decides. TAS degrades less here because any running
thread can take it, which is the unfairness again, this time helping.

`std::mutex` is the only one that handles oversubscription well, because waiters stop spinning and
sleep in the kernel. On Darwin it's a pthread mutex, which by default lets a running thread take
a free lock ahead of sleepers (hence its ~0.99 reacquire), so it gets TAS-like throughput without
the burnt cores. The rule of thumb: spin only when the critical section is shorter than a context
switch *and* you know every thread in the queue has a core. Otherwise use a mutex, ideally one that
spins briefly before sleeping.

## Priority inversion on macOS

macOS schedules by QoS class (user-interactive, user-initiated, utility, background). Say a
background-QoS thread holds a spinlock and a user-interactive thread wants it. The high-QoS thread
spins on a core, and the scheduler may never run the low-QoS holder: there's always a more
important thread runnable, namely the one spinning. The holder can't finish, so the spinner never
gets the lock. That's priority inversion, and for a pure spinlock it can last indefinitely.

That's why Apple deprecated `OSSpinLock` (macOS 10.12) in favor of `os_unfair_lock`. The
replacement stores the owner's thread id in the lock word, so when a waiter blocks, the kernel knows
whom it's waiting on and can boost that thread's priority until it unlocks (*priority donation*).
None of the locks here can do that. TAS, ticket and MCS have no owner the kernel can see. So on
macOS they belong in code where every thread involved runs at the same QoS, and anything that could
cross QoS classes should use `std::mutex` or `os_unfair_lock`.

## Verification

`test/test_locks.cpp` runs one typed suite over both locks: `try_lock` only when free, use with
`std::lock_guard`/`std::unique_lock`, and mutual-exclusion stress at 2 and 8 threads (a plain
counter that must not lose updates, and an `inside` count that must never see two holders), all
under TSan and ASan via `scripts/check.sh`. FIFO tests are per lock: the ticket test waits on
`queue_length_approx()` so each thread has its ticket before the next one starts; MCS has no
counter, so its test counts `mcs_lock_enqueued` hook calls instead. Each one checks
that the grants come in arrival order, and that `try_lock` fails while anyone waits.
