#pragma once
#include <atomic>
#include <cstdint>
#include <thread>
#include <utility>

#include "lockfree/atomic_backoff.hpp"
#include "lockfree/detail/atomic_ref.hpp"
#include "lockfree/detail/cache_line.hpp"
#include "lockfree/detail/test_hook.hpp"

namespace lockfree {

// Queue lock (Mellor-Crummey & Scott): every waiter spins on its own node.
//
//   lock:   me.locked = true; pred = tail_.exchange(&me)
//           if pred: pred->next = &me; wait until !me.locked
//   unlock: if nobody linked behind us and tail_ is still us: tail_ = null
//           else: wait for the link, then next->locked = false
//
// Like TicketSpinlock it's FIFO (the order of the exchanges is the order of
// the hand-offs), but where every ticket waiter polls the one serving_ line,
// an MCS waiter polls a line nobody else reads. An unlock touches exactly one
// waiter's line instead of invalidating all of them.
//
// Two ways to use it:
//  - lock(node) / unlock(node), or ScopedLock, with a Node you own (usually
//    on the stack). No allocation, works with any nesting.
//  - lock() / try_lock() / unlock(), so std::lock_guard and std::unique_lock
//    work. Nodes come from a per-thread cache, which allocates only the
//    first time a thread holds more MCS locks at once than ever before.
//    unlock() must run on the thread that locked (as for std::mutex).
// Don't mix the two forms on one acquisition. Not recursive.
class McsLock {
public:
    // One per waiter. Its own line, so a waiter's spinning doesn't share a
    // line with a neighbour's node (or whatever sits next to it on the stack).
    struct alignas(detail::cache_line_size) Node {
        detail::atomic<Node*> next{nullptr};
        detail::atomic<bool> locked{false};
        Node* cache_next = nullptr; // thread-local node cache only
    };

    McsLock() = default;
    McsLock(const McsLock&) = delete;
    McsLock& operator=(const McsLock&) = delete;

    void lock(Node& me) noexcept {
        me.next.store(nullptr, std::memory_order_relaxed);
        me.locked.store(true, std::memory_order_relaxed);
        // Release: whoever queues behind us reads &me from its own exchange
        // and then writes me.next; our reset above must come before that
        // write, not overwrite it. Acquire: if the lock was free, the null we
        // read came from the last unlock's CAS, and we need its critical
        // section to happen-before ours.
        Node* pred = tail_.exchange(&me, std::memory_order_acq_rel);
        LOCKFREE_TEST_HOOK("mcs_lock_enqueued");
        if (pred == nullptr) return;

        // Release pairs with the acquire load of next in unlock: the holder
        // that hands off to us must see locked == true before it clears it.
        pred->next.store(&me, std::memory_order_release);
        std::uint32_t polls = 0;
        // Acquire pairs with the hand-off store in unlock.
        while (me.locked.load(std::memory_order_acquire)) {
            cpu_relax();
            // The holder may be descheduled; spinning then only takes its core.
            if (++polls > yield_after) std::this_thread::yield();
        }
    }

    // Succeeds only if nobody holds or waits, so it never jumps the queue.
    bool try_lock(Node& me) noexcept {
        me.next.store(nullptr, std::memory_order_relaxed);
        me.locked.store(true, std::memory_order_relaxed);
        Node* expected = nullptr;
        // acq_rel for the same two reasons as the exchange in lock().
        return tail_.compare_exchange_strong(expected, &me, std::memory_order_acq_rel,
                                             std::memory_order_relaxed);
    }

    void unlock(Node& me) noexcept {
        // Acquire pairs with the successor's link store: we read its node
        // below, and its locked = true must not land after our false.
        Node* succ = me.next.load(std::memory_order_acquire);
        if (succ == nullptr) {
            Node* expected = &me;
            // Release: the next locker reads this null in its exchange and
            // synchronizes with our critical section.
            if (tail_.compare_exchange_strong(expected, nullptr, std::memory_order_release,
                                              std::memory_order_relaxed)) {
                return;
            }
            // tail_ moved, so someone has exchanged in behind us but hasn't
            // written our next yet. It's a couple of instructions away from
            // doing so; we can't leave before then, or the link would land
            // in a node we no longer own.
            std::uint32_t polls = 0;
            while ((succ = me.next.load(std::memory_order_acquire)) == nullptr) {
                cpu_relax();
                if (++polls > yield_after) std::this_thread::yield();
            }
        }
        LOCKFREE_TEST_HOOK("mcs_unlock_before_handoff");
        // After this store the successor owns the lock and we never touch
        // its node again, and nobody touches ours: it's free to reuse.
        succ->locked.store(false, std::memory_order_release);
    }

    void lock() noexcept {
        Node& n = node_cache().take();
        lock(n);
        holder_ = &n; // written and read only by the holder
    }

    bool try_lock() noexcept {
        NodeCache& cache = node_cache();
        Node& n = cache.take();
        if (!try_lock(n)) {
            cache.give(n);
            return false;
        }
        holder_ = &n;
        return true;
    }

    void unlock() noexcept {
        Node& n = *holder_;
        unlock(n);
        node_cache().give(n);
    }

    // RAII over the explicit-node form.
    class ScopedLock {
    public:
        explicit ScopedLock(McsLock& lock) noexcept : lock_(lock) { lock_.lock(node_); }
        ~ScopedLock() { lock_.unlock(node_); }
        ScopedLock(const ScopedLock&) = delete;
        ScopedLock& operator=(const ScopedLock&) = delete;

    private:
        McsLock& lock_;
        Node node_;
    };

    // Held or queued for at some recent moment. For tests and stats.
    bool is_locked_approx() const noexcept { return tail_.load(std::memory_order_relaxed) != nullptr; }

private:
    static constexpr std::uint32_t yield_after = 1024;

    // Intrusive free list of nodes for the Lockable form. A node goes back
    // only after unlock(node) returned, when (see above) nothing references
    // it any more. Nodes are freed when the thread exits.
    struct NodeCache {
        Node* head = nullptr;

        // new can only fail with bad_alloc, which ends the program here
        // (callers are noexcept); it happens at most once per nesting depth.
        Node& take() noexcept {
            if (head == nullptr) return *new Node;
            Node* n = head;
            head = n->cache_next;
            return *n;
        }
        void give(Node& n) noexcept {
            n.cache_next = head;
            head = &n;
        }
        ~NodeCache() {
            while (head != nullptr) delete std::exchange(head, head->cache_next);
        }
    };

    static NodeCache& node_cache() noexcept {
        thread_local NodeCache cache;
        return cache;
    }

    alignas(detail::cache_line_size) detail::atomic<Node*> tail_{nullptr};
    Node* holder_ = nullptr;
};

} // namespace lockfree
