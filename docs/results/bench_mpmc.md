# bench_mpmc

14 CPUs, 2026-11-30T10:20:25-06:00, benchmark library build: release. Raw data: [raw/bench_mpmc.json](raw/bench_mpmc.json).

**M items/s (higher is better)**

| series \ threads | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| `BM_MpmcQueue` | 149 | 99.3 | 6.56 | 12.9 |
| `BM_MutexQueue` | 53.0 | 22.0 | 28.1 | 33.2 |

![bench_mpmc: M items/s (higher is better)](bench_mpmc.png)
