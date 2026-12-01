#pragma once
#include <atomic>
#include <cassert>
#include <cstdint>
#include <utility>

#include "lockfree/detail/atomic_ref.hpp"
#include "lockfree/detail/tagged_ptr.hpp"
#include "lockfree/detail/test_hook.hpp"

namespace lockfree {

// A shared pointer you can load and store from many threads at once without
// a lock, using split reference counts.
//
// The hard part of an atomic shared_ptr is load(): read the control block
// pointer, then bump its count. In between, another thread can store a new
// value, drop the last reference and free the block, so the increment lands
// in freed memory. std::atomic<std::shared_ptr> in libstdc++/libc++ closes
// that window with a lock (or a spinlock bit in the pointer).
//
// Split counts close it without one. The slot holds {block, borrows}: a
// reader first bumps `borrows` in the same CAS that reads the pointer, so the
// pointer and the claim on it are taken in one atomic step. While a borrow is
// outstanding the block can't be freed, because whoever swaps the block out
// of the slot adds the slot's borrows to the block's own `strong` count. The
// reader then takes a real reference (strong += 1) and gives the borrow back.
//
//   load:    CAS slot {p, b} -> {p, b + 1}      borrow
//            p->strong += 1                     own reference
//            if slot still holds p: CAS {p, b'} -> {p, b' - 1}
//            else: p->strong -= 1               (the borrow went into strong)
//   store:   new->strong += W - 1               the slot's reference weighs W
//            old = slot.exchange({new, 0})
//            old->strong += old.borrows - W + 1 the caller gets a plain reference
//
// Why the slot's reference is heavy (W = 2^32) instead of 1: between the
// storer's exchange and its strong += borrows, a reader can see that p left
// the slot, give back its borrow (-1) and then drop its own reference (-1).
// Those two decrements arrive before the matching increment. With a slot
// reference worth 1 that is enough to hit zero and free p while the storer
// is still about to touch it (the first version did exactly that; ASan caught
// it in the stress test). With W the count stays far above zero until the
// storer settles it, and borrows never get anywhere near 2^32.
//
// Borrows don't care which "incarnation" of a block they're counted in. If p
// is swapped out and later stored again, a reader that borrowed the first
// time may give its borrow back to the second incarnation: the first one
// left a +1 in strong that never got returned, the second one ends up -1
// short when it's swapped out, and the two cancel. So the borrow count is
// signed and there's no ABA tag. The reader holds its own reference before it
// gives the borrow back, so the block can't be freed and reused at the same
// address in between.
//
// Wide (16-byte CAS: every ARM64 Mac, x86-64 clang -mcx16) keeps the borrows
// in a full 64-bit word. Packed keeps them in the top 16 bits next to a
// 48-bit pointer, like detail::TaggedAtomic; it limits a slot to about 32k
// loads in flight at once.
template <typename T>
class SharedPtr;

namespace detail {

template <typename T>
struct SharedBlock {
    template <typename... Args>
    explicit SharedBlock(Args&&... args) : value(std::forward<Args>(args)...) {}

    atomic<std::int64_t> strong{1};
    T value;
};

template <typename Block>
struct CountedPtr {
    Block* ptr = nullptr;
    std::int64_t borrows = 0;

    friend bool operator==(const CountedPtr&, const CountedPtr&) = default;
};

template <typename Block, bool Wide>
class AtomicCountedPtr;

template <typename Block>
class AtomicCountedPtr<Block, true> {
public:
    using Value = CountedPtr<Block>;

    Value load(std::memory_order order) const noexcept {
        WideTaggedPair raw = word_.load(order);
        return {static_cast<Block*>(raw.ptr), static_cast<std::int64_t>(raw.tag)};
    }
    Value exchange(Value v, std::memory_order order) noexcept {
        WideTaggedPair raw = word_.exchange(to_raw(v), order);
        return {static_cast<Block*>(raw.ptr), static_cast<std::int64_t>(raw.tag)};
    }
    bool compare_exchange_weak(Value& expected, Value desired, std::memory_order success,
                               std::memory_order failure) noexcept {
        WideTaggedPair want = to_raw(expected);
        bool ok = word_.compare_exchange_weak(want, to_raw(desired), success, failure);
        if (!ok) expected = {static_cast<Block*>(want.ptr), static_cast<std::int64_t>(want.tag)};
        return ok;
    }

private:
    static WideTaggedPair to_raw(Value v) noexcept {
        return {v.ptr, static_cast<std::uint64_t>(v.borrows)};
    }
    atomic<WideTaggedPair> word_{WideTaggedPair{nullptr, 0}};
};

template <typename Block>
class AtomicCountedPtr<Block, false> {
    static_assert(sizeof(void*) == 8, "the packed form needs 64-bit pointers");

public:
    using Value = CountedPtr<Block>;
    static constexpr int ptr_bits = 48;
    static constexpr std::uint64_t ptr_mask = (std::uint64_t{1} << ptr_bits) - 1;

    Value load(std::memory_order order) const noexcept { return unpack(word_.load(order)); }
    Value exchange(Value v, std::memory_order order) noexcept {
        return unpack(word_.exchange(pack(v), order));
    }
    bool compare_exchange_weak(Value& expected, Value desired, std::memory_order success,
                               std::memory_order failure) noexcept {
        std::uint64_t want = pack(expected);
        bool ok = word_.compare_exchange_weak(want, pack(desired), success, failure);
        if (!ok) expected = unpack(want);
        return ok;
    }

private:
    static std::uint64_t pack(Value v) noexcept {
        auto bits = reinterpret_cast<std::uintptr_t>(v.ptr);
        assert((bits & ~ptr_mask) == 0 && "pointer doesn't fit in 48 bits");
        assert(v.borrows >= INT16_MIN && v.borrows <= INT16_MAX && "too many loads in flight");
        auto count = static_cast<std::uint16_t>(static_cast<std::int16_t>(v.borrows));
        return (std::uint64_t{count} << ptr_bits) | bits;
    }
    static Value unpack(std::uint64_t word) noexcept {
        auto count = static_cast<std::int16_t>(static_cast<std::uint16_t>(word >> ptr_bits));
        return {reinterpret_cast<Block*>(static_cast<std::uintptr_t>(word & ptr_mask)), count};
    }
    atomic<std::uint64_t> word_{0};
};

// What one slot's reference is worth in SharedBlock::strong. See the top
// comment; use_count() folds it back to 1.
inline constexpr std::int64_t slot_weight = std::int64_t{1} << 32;

// Adds `delta` to a block's strong count and frees it if that was the last
// reference. acq_rel as in any shared_ptr: release so our uses of the value
// happen-before the delete, acquire so the deleting thread sees everyone's.
template <typename Block>
void add_strong(Block* b, std::int64_t delta) noexcept {
    if (delta == 0) return;
    if (b->strong.fetch_add(delta, std::memory_order_acq_rel) + delta == 0) delete b;
}

} // namespace detail

// Minimal single-threaded-handle shared pointer: copies of one SharedPtr may
// live on different threads (the count is atomic), but one SharedPtr object
// isn't safe to modify from two threads; that's what AtomicSharedPtr is for.
template <typename T>
class SharedPtr {
    using Block = detail::SharedBlock<T>;

public:
    SharedPtr() noexcept = default;
    SharedPtr(const SharedPtr& o) noexcept : block_(o.block_) {
        // Relaxed: we already hold a reference, so the block is alive and
        // there's nothing new to synchronize with (same as std::shared_ptr).
        if (block_) block_->strong.fetch_add(1, std::memory_order_relaxed);
    }
    SharedPtr(SharedPtr&& o) noexcept : block_(std::exchange(o.block_, nullptr)) {}
    SharedPtr& operator=(SharedPtr o) noexcept {
        std::swap(block_, o.block_);
        return *this;
    }
    ~SharedPtr() { reset(); }

    template <typename... Args>
    static SharedPtr make(Args&&... args) {
        return SharedPtr(new Block(std::forward<Args>(args)...));
    }

    void reset() noexcept {
        if (block_) detail::add_strong(std::exchange(block_, nullptr), -1);
    }

    T* get() const noexcept { return block_ ? &block_->value : nullptr; }
    T& operator*() const noexcept { return block_->value; }
    T* operator->() const noexcept { return &block_->value; }
    explicit operator bool() const noexcept { return block_ != nullptr; }

    // Handles plus one per AtomicSharedPtr slot holding the object.
    // Approximate under concurrency, and a slot's outstanding borrows aren't
    // in it until the slot lets go of the block.
    std::int64_t use_count() const noexcept {
        if (!block_) return 0;
        const std::int64_t s = block_->strong.load(std::memory_order_relaxed);
        return s / detail::slot_weight + s % detail::slot_weight;
    }

    friend bool operator==(const SharedPtr& a, const SharedPtr& b) noexcept {
        return a.block_ == b.block_;
    }

private:
    template <typename, bool>
    friend class AtomicSharedPtr;

    explicit SharedPtr(Block* b) noexcept : block_(b) {}
    Block* release() noexcept { return std::exchange(block_, nullptr); }

    Block* block_ = nullptr;
};

template <typename T, bool Wide = detail::wide_cas_is_lock_free>
class AtomicSharedPtr {
    using Block = detail::SharedBlock<T>;
    using Slot = detail::AtomicCountedPtr<Block, Wide>;
    using Counted = typename Slot::Value;

public:
    AtomicSharedPtr() noexcept = default;
    explicit AtomicSharedPtr(SharedPtr<T> p) noexcept {
        slot_.exchange({to_slot(std::move(p)), 0}, std::memory_order_relaxed);
    }
    AtomicSharedPtr(const AtomicSharedPtr&) = delete;
    AtomicSharedPtr& operator=(const AtomicSharedPtr&) = delete;
    ~AtomicSharedPtr() { drop(slot_.load(std::memory_order_relaxed)); }

    SharedPtr<T> load() const noexcept {
        // 1. Borrow. Acquire pairs with the release in store/CAS, so the
        //    value the storer built is visible before we hand it out.
        Counted cur = slot_.load(std::memory_order_relaxed);
        do {
            if (cur.ptr == nullptr) return {};
        } while (!slot_.compare_exchange_weak(cur, {cur.ptr, cur.borrows + 1},
                                              std::memory_order_acquire,
                                              std::memory_order_relaxed));
        Block* b = cur.ptr;
        LOCKFREE_TEST_HOOK("atomic_shared_ptr_load_borrowed");

        // 2. Own reference. Relaxed: the borrow already keeps b alive.
        b->strong.fetch_add(1, std::memory_order_relaxed);

        // 3. Give the borrow back to whoever counts borrows for b now.
        // Release: our strong increment must come before the borrow
        // disappears, or a storer could read the smaller count, add it to
        // strong ahead of our +1 and free the block under us. The storer's
        // acq_rel exchange reads our CAS, so our +1 is ordered first.
        Counted now = slot_.load(std::memory_order_relaxed);
        while (now.ptr == b) {
            if (slot_.compare_exchange_weak(now, {b, now.borrows - 1}, std::memory_order_release,
                                            std::memory_order_relaxed))
                return SharedPtr<T>(b);
        }
        // b left the slot and our borrow was moved into strong. We hold a
        // reference of our own, so this can't be the last one.
        b->strong.fetch_sub(1, std::memory_order_relaxed);
        return SharedPtr<T>(b);
    }

    void store(SharedPtr<T> p) noexcept { exchange(std::move(p)); }

    SharedPtr<T> exchange(SharedPtr<T> p) noexcept {
        // acq_rel: release publishes p's value to the next loader; acquire
        // pairs with readers' borrow returns (see load step 3).
        Counted old = slot_.exchange({to_slot(std::move(p)), 0}, std::memory_order_acq_rel);
        if (old.ptr == nullptr) return {};
        // The borrows move into strong and the slot's heavy reference turns
        // into one plain reference, which goes to the caller. Can't hit zero:
        // that plain reference is still in the count.
        detail::add_strong(old.ptr, old.borrows - detail::slot_weight + 1);
        return SharedPtr<T>(old.ptr);
    }

    // Like std::atomic: if the slot holds `expected`'s block, replace it with
    // `desired` and return true; otherwise load the current value into
    // `expected` and return false. Compares blocks, not values.
    bool compare_exchange_strong(SharedPtr<T>& expected, SharedPtr<T> desired) noexcept {
        // Weigh desired's reference up front; it's undone if the CAS fails.
        // We hold a reference to it the whole time, so neither can free it.
        if (desired.block_)
            desired.block_->strong.fetch_add(detail::slot_weight - 1, std::memory_order_relaxed);
        for (;;) {
            Counted cur = slot_.load(std::memory_order_relaxed);
            while (cur.ptr == expected.block_) {
                if (slot_.compare_exchange_weak(cur, {desired.block_, 0},
                                                std::memory_order_acq_rel,
                                                std::memory_order_relaxed)) {
                    desired.release(); // its reference now belongs to the slot
                    // Borrows move into strong and the slot's reference goes
                    // away. `expected` still holds one, so this never frees.
                    drop(cur);
                    return true;
                }
            }
            // Strong: only fail if the slot really holds something else. It
            // may have changed back between the check and this load.
            SharedPtr<T> now = load();
            if (now.block_ != expected.block_) {
                expected = std::move(now);
                if (desired.block_)
                    desired.block_->strong.fetch_sub(detail::slot_weight - 1,
                                                     std::memory_order_relaxed);
                return false;
            }
        }
    }

private:
    // Turns a handle's plain reference into the slot's heavy one. Relaxed:
    // we hold a reference, and the release that publishes the block to
    // loaders is the exchange/CAS that installs it.
    static Block* to_slot(SharedPtr<T> p) noexcept {
        Block* b = p.release();
        if (b) b->strong.fetch_add(detail::slot_weight - 1, std::memory_order_relaxed);
        return b;
    }

    static void drop(Counted c) noexcept {
        if (c.ptr) detail::add_strong(c.ptr, c.borrows - detail::slot_weight);
    }

    mutable Slot slot_;
};

} // namespace lockfree
