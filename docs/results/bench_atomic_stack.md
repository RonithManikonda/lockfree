# bench_atomic_stack

14 CPUs, 2026-11-30T10:20:27-06:00, benchmark library build: release. Raw data: [raw/bench_atomic_stack.json](raw/bench_atomic_stack.json).

**M items/s (higher is better)**

| series \ threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| `BM_AtomicStack` | 72.2 | 9.42 | 14.2 | 4.00 |
| `BM_MutexStack` | 128 | 13.4 | 28.6 | 44.4 |

![bench_atomic_stack: M items/s (higher is better)](bench_atomic_stack.png)
