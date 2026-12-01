#include "lockfree/atomic_shared_ptr.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <string_view>
#include <type_traits>

#include "stress_harness.hpp"
#include "tracked.hpp"

using lockfree::AtomicSharedPtr;
using lockfree::SharedPtr;
using lockfree::detail::ScopedTestHook;
using lockfree::test::Tracked;

namespace {

// Both slot layouts on every machine: the Mac would otherwise only ever
// test the wide one, and Linux gcc only the packed one.
template <bool Wide>
struct Layout {
    static constexpr bool wide = Wide;
};

template <typename L>
class AtomicSharedPtrTest : public lockfree::test::TrackedTest {
protected:
    using Ptr = SharedPtr<Tracked>;
    using Atomic = AtomicSharedPtr<Tracked, L::wide>;
};

// The wide layout needs a lock-free 16-byte CAS; on x86-64 Linux without
// -mcx16 it would go through libatomic, which nothing links.
using Layouts = std::conditional_t<lockfree::detail::wide_cas_is_lock_free,
                                   ::testing::Types<Layout<true>, Layout<false>>,
                                   ::testing::Types<Layout<false>>>;
TYPED_TEST_SUITE(AtomicSharedPtrTest, Layouts);

TYPED_TEST(AtomicSharedPtrTest, StartsEmpty) {
    typename TestFixture::Atomic a;
    EXPECT_FALSE(a.load());
}

TYPED_TEST(AtomicSharedPtrTest, StoreThenLoadSharesTheObject) {
    using Ptr = typename TestFixture::Ptr;
    typename TestFixture::Atomic a;
    a.store(Ptr::make(7));
    Ptr p = a.load();
    ASSERT_TRUE(p);
    EXPECT_EQ(p->value, 7);
    EXPECT_EQ(Tracked::live.load(), 1);
    // The slot's reference plus p's.
    EXPECT_EQ(p.use_count(), 2);
    EXPECT_EQ(a.load(), p);
}

TYPED_TEST(AtomicSharedPtrTest, StoreReleasesTheOldValue) {
    using Ptr = typename TestFixture::Ptr;
    typename TestFixture::Atomic a(Ptr::make(1));
    a.store(Ptr::make(2));
    EXPECT_EQ(Tracked::live.load(), 1);
    EXPECT_EQ(a.load()->value, 2);
    a.store(Ptr{});
    EXPECT_EQ(Tracked::live.load(), 0);
}

TYPED_TEST(AtomicSharedPtrTest, ExchangeHandsBackTheOldReference) {
    using Ptr = typename TestFixture::Ptr;
    typename TestFixture::Atomic a(Ptr::make(1));
    Ptr old = a.exchange(Ptr::make(2));
    ASSERT_TRUE(old);
    EXPECT_EQ(old->value, 1);
    EXPECT_EQ(old.use_count(), 1);
    EXPECT_EQ(Tracked::live.load(), 2);
}

TYPED_TEST(AtomicSharedPtrTest, CompareExchange) {
    using Ptr = typename TestFixture::Ptr;
    Ptr one = Ptr::make(1);
    typename TestFixture::Atomic a(one);

    Ptr wrong = Ptr::make(1); // equal value, different object: must fail
    EXPECT_FALSE(a.compare_exchange_strong(wrong, Ptr::make(9)));
    EXPECT_EQ(wrong, one) << "a failed CAS loads the current value";

    Ptr expected = one;
    EXPECT_TRUE(a.compare_exchange_strong(expected, Ptr::make(2)));
    EXPECT_EQ(a.load()->value, 2);
    // `one`, `expected` and `wrong` (the failed CAS loaded it); the slot let go.
    EXPECT_EQ(one.use_count(), 3);
}

TYPED_TEST(AtomicSharedPtrTest, DestructorReleasesTheSlot) {
    using Ptr = typename TestFixture::Ptr;
    Ptr kept;
    {
        typename TestFixture::Atomic a(Ptr::make(3));
        kept = a.load();
    }
    EXPECT_EQ(kept.use_count(), 1);
    kept.reset();
    EXPECT_EQ(Tracked::live.load(), 0);
}

// The race split counts exist for: a reader has read the pointer, and before
// it takes its own reference, another thread replaces the value and drops
// every other reference to the old one. The borrow must keep the old object
// alive (ASan reports a use-after-free otherwise) and the reader gets it.
TYPED_TEST(AtomicSharedPtrTest, ReplacedWhileALoadIsHalfway) {
    using Ptr = typename TestFixture::Ptr;
    typename TestFixture::Atomic a(Ptr::make(1));
    Ptr got;
    {
        ScopedTestHook hook([&](std::string_view where) {
            if (where != "atomic_shared_ptr_load_borrowed") return;
            a.store(Ptr::make(2)); // the slot held the only reference to 1
            EXPECT_EQ(Tracked::live.load(), 2) << "borrowed object freed under the reader";
        });
        got = a.load();
    }
    ASSERT_TRUE(got);
    EXPECT_EQ(got->value, 1);
    EXPECT_EQ(got.use_count(), 1);
    got.reset();
    EXPECT_EQ(Tracked::live.load(), 1); // only 2, in the slot
}

// The same object leaves the slot and comes back while a load is halfway.
// The reader then returns its borrow to the second incarnation, whose count
// never included it. The +1 left in strong and the -1 in the slot cancel, so
// nothing leaks and nothing is freed early (TrackedTest checks both).
TYPED_TEST(AtomicSharedPtrTest, SameObjectStoredBackWhileALoadIsHalfway) {
    using Ptr = typename TestFixture::Ptr;
    Ptr one = Ptr::make(1);
    typename TestFixture::Atomic a(one);
    Ptr got;
    {
        ScopedTestHook hook([&](std::string_view where) {
            if (where != "atomic_shared_ptr_load_borrowed") return;
            a.store(Ptr::make(2));
            a.store(one);
        });
        got = a.load();
    }
    EXPECT_EQ(got, one);
    // Mid-way the count reads 4 for three real holders (one, got, the slot):
    // the first incarnation's +1 is waiting for the slot's -1 borrow.
    EXPECT_EQ(one.use_count(), 4);
    a.store(Ptr{});
    EXPECT_EQ(one.use_count(), 2);
    got.reset();
    EXPECT_EQ(one.use_count(), 1);
}

// Readers check that what they load is a whole, still-alive object while
// writers keep replacing it. A value is (n, n * 3); a freed or half-built
// object would break that (and ASan/TSan would report it directly).
struct Pair {
    std::uint64_t n;
    std::uint64_t triple;
};

template <typename L>
class AtomicSharedPtrStress : public lockfree::test::StressTest {};
TYPED_TEST_SUITE(AtomicSharedPtrStress, Layouts);

TYPED_TEST(AtomicSharedPtrStress, ReadersAndWritersAndCas) {
    using Ptr = SharedPtr<Pair>;
    AtomicSharedPtr<Pair, TypeParam::wide> a(Ptr::make(Pair{0, 0}));
    const std::uint64_t per_thread = lockfree::test::scaled(20000);
    std::atomic<std::uint64_t> torn{0}, cas_wins{0};

    lockfree::test::run_stress(8, [&](std::size_t index, lockfree::test::StressRng& rng) {
        for (std::uint64_t i = 0; i < per_thread; ++i) {
            if (index < 2) {
                const std::uint64_t n = (index << 32) | i;
                a.store(Ptr::make(Pair{n, n * 3}));
            } else if (index < 4) {
                Ptr cur = a.load();
                const std::uint64_t n = cur->n + 1;
                if (a.compare_exchange_strong(cur, Ptr::make(Pair{n, n * 3})))
                    cas_wins.fetch_add(1, std::memory_order_relaxed);
            } else {
                Ptr p = a.load();
                if (!p || p->triple != p->n * 3) torn.fetch_add(1, std::memory_order_relaxed);
            }
            lockfree::test::maybe_delay(rng);
        }
    });

    EXPECT_EQ(torn.load(), 0u);
    EXPECT_GT(cas_wins.load(), 0u);
    Ptr last = a.load();
    a.store(Ptr{});
    EXPECT_EQ(last.use_count(), 1) << "borrow accounting drifted";
}

} // namespace
